"""
(c) Inria

Tara Pacific importers: build an imagefolder from the public EcoTaxa projects that hold
the images of Mériguet et al. (2025, ESSD 17, 2761-2792).

Why this source has no archive
------------------------------
Every other importer in this package downloads an archive and rearranges it. The four
SEANOE deposits this milestone answers (10.17882/102694, /102697, /102336, /102537)
publish EcoTaxa **TSV exports** — per-object metadata, no vignettes — and say so
themselves: "All images and their taxonomic annotations are available in the open-access
EcoTaxa project at these links". EcoTaxa's own archive export needs an account
(``POST /api/object_set/export`` answers ``403 Not authenticated`` anonymously), so the
only anonymous route to the images is the pair of public read endpoints wrapped by
:mod:`planktonzilla.dataset_import.ecotaxa_client`.

So the lifecycle is re-seated rather than re-implemented:

  * ``_download_and_extract`` has no archive to fetch and says so instead of raising on an
    empty ``download_uris``. What it does obtain is the manifests, where no step before it
    has (``pz_import_dataset`` runs no other);
  * the per-object MANIFEST is a SIDECAR — the base class's name for a build-time input
    outside the archive lifecycle that every run needs, imagefolder reused or not. It is
    exactly that: ``_prepare_imagefolder`` reads it to lay out the images, and
    :class:`~planktonzilla.dataset_import.metadata_sources.live.TaraPacificMetadata`
    reads it again for each object's coordinates, date and depth. Fetching
    it through ``ensure_sidecars`` also means the pre-flight probes it where the run would
    take it from (``pz_planktonzilla dry_run=true`` reports it under ``sidecars:``) instead
    of discovering a dead host hours in: by default the backup's pinned copy, and its
    EcoTaxa project only for a manifest the backup does not pin, as the fallback of one
    it cannot serve, or under ``raw_files_from=origin`` (see the backup route below);
  * ``_prepare_imagefolder`` fetches one vignette per object into
    ``<class dir>/<objid>.jpg``, resumably.

Class dirs are named from the COMMITTED ``tara_pacific_classes.tsv`` map keyed by the
manifest's ``classif_id``, never from the live ``display_name`` — see
:mod:`planktonzilla.dataset_import.tara_pacific_layout` for why (EcoTaxa renames taxa in
place, and a renamed class dir would silently repoint every ``Raw_Labels`` join key).

The backup route
----------------
One request per vignette is what EcoTaxa allows an anonymous client, not what a build
wants: 2.35 million of them across the four sources, hours of walking a service that is
somebody else's, and a manifest that is paged from a LIVE annotation database, so two
builds a month apart need not import the same objects. ``pz_backup_sources`` therefore
keeps both in the Hub backup — each manifest as it was paged, and the vault's
files, unmodified, packed into tar shards — and with a backup in use
(``raw_files_from`` other than ``origin``) the importer reads them from there:

  * a manifest is a PINNED raw file like any archive: a missing one comes from the
    backup, and one on disk that is the pinned file is kept. It is also the companion
    of the imagefolder laid out from it, since it decides which objects exist, their
    class dir and, through the metadata step, every row's metadata. So a manifest on disk
    that is NOT the pinned file (an earlier run paged it from EcoTaxa) is replaced by
    the backup's copy only while the imagefolder holds no vignette, or on a forced
    download, which removes that imagefolder first. Under an imagefolder that was
    built from it, it is kept and said to be another file: the pinned manifest under
    images laid out by another one would describe an imagefolder that is not on disk;
  * the vignettes are read out of the shards, one pass over each, straight into
    ``<class dir>/<objid>.jpg``. A shard is data from the network: its member names are
    only ever looked up, never used as paths;
  * EcoTaxa stays the fallback for whatever the backup cannot serve (a manifest, a whole
    shard, a single vignette), reached exactly as it is without a backup. Under
    ``raw_files_from=backup_only`` there is no fallback and that is an error instead.
"""

import csv
import os
import shutil
import tarfile
from contextlib import closing
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

from planktonzilla.dataset_import import ecotaxa_client, source_backup, tara_pacific_layout
from planktonzilla.dataset_import.dataset_importer import DatasetImporter, is_dir_empty
from planktonzilla.dataset_import.metadata_sources.live import TaraPacificMetadata
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# Sibling of raw_dir / imagefolder_dir under the RUN's data_dir, following the
# `global_uvp5_aux` / `frepj_tables` idiom. One directory for all four sources: the seven
# EcoTaxa projects are disjoint, so one file per project can never be claimed by two
# sources, and a machine that builds several of them keeps ONE copy of each manifest.
MANIFESTS_DIRNAME = "tara_pacific_manifests"


def manifest_name(project_id: int) -> str:
    """The manifest file name for one EcoTaxa project."""
    return f"ecotaxa_project_{project_id}.tsv"


def manifest_paths(manifests_dir: str | Path, project_ids) -> list[Path]:
    """Where one source's manifests live, in project order."""
    manifests_dir = Path(manifests_dir)
    return [manifests_dir / manifest_name(project_id) for project_id in project_ids]


# The most of one shard member that is held in memory while it is copied out. A vignette
# is a few kilobytes, so nearly every one is a single read; the bound is there for the
# member that is not what a vignette should be.
COPY_BUFFER_BYTES = 1024 * 1024


def _part_path(destination: Path) -> Path:
    """Where a file is written until it is complete, before it is renamed to ``destination``.

    The name ``ecotaxa_client._fetch_one_image`` uses, for its reasons: a killed run
    leaves a partial file rather than a truncated one under the real name, and the dot
    keeps a leftover out of the imagefolder loader's sight.
    """
    return destination.parent / f".{destination.name}.part"


def _copy_atomically(source: Path, destination: Path) -> None:
    """Copy ``source`` to ``destination`` so that it holds the whole file or what it held before."""
    partial = _part_path(destination)
    try:
        shutil.copyfile(source, partial)
        os.replace(partial, destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _write_member(stream, size: int, destination: Path) -> None:
    """Copy one shard member of ``size`` bytes from ``stream`` to ``destination``, atomically.

    The count is checked because ``destination.exists()`` is all a later run asks before
    it takes a vignette for complete: a member that ran short of the size its header
    announces must not be left under that name. ``tarfile`` reports a shard that ends in
    the middle of a member, and a stream that simply stops is reported here the same
    way, so that both are one case to the caller: a shard that could not be read.

    Raises:
        tarfile.ReadError: If the member ends before ``size`` bytes. Nothing is kept of it.
    """
    partial = _part_path(destination)
    try:
        written = 0
        with open(partial, "wb") as handle:
            while chunk := stream.read(COPY_BUFFER_BYTES):
                handle.write(chunk)
                written += len(chunk)
        if written != size:
            raise tarfile.ReadError(f"a member of {size} bytes ended after {written}")
        os.replace(partial, destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


class TaraPacificDatasetImporter(TaraPacificMetadata, DatasetImporter):
    """Base importer for one Tara Pacific source, assembled from public EcoTaxa projects.

    Concrete subclasses set :attr:`SOURCE_NAME` only. They exist as separate classes
    rather than one class configured four ways because ``DatasetImporter.__post_init__``
    derives ``imagefolder_dir`` and ``raw_dir`` from the CLASS name: four configs sharing
    one class would share one imagefolder and overwrite each other.

    ``ecotaxa_projects`` defaults to the project ids recorded in
    :data:`tara_pacific_layout.SOURCES`; a config (or a test) may override it.

    With a backup in use (``self.backup``, see the base class) the manifests and the
    vignettes are read from the source's folder of the Hub backup, and EcoTaxa
    is asked only for what the backup cannot serve. Without one, every method here does
    what it did before there was a backup.
    """

    #: Key into :data:`tara_pacific_layout.SOURCES`; set by every concrete subclass.
    SOURCE_NAME = ""

    #: Overridden by tests to point the class map at a fixture.
    CLASSES_TSV = tara_pacific_layout.CLASSES_TSV

    def __post_init__(self):
        super().__post_init__()
        if not self.SOURCE_NAME:
            raise ValueError(f"{type(self).__name__} must set SOURCE_NAME; it names the source in tara_pacific_layout.")
        self.manifests_dir = self.data_dir / MANIFESTS_DIRNAME
        # What this importer has done and said about its manifests already. One process
        # settles them more than once on one importer, by design: `pz_planktonzilla` calls
        # ensure_sidecars for every source before the first import and again at the
        # source's turn, and import_dataset() obtains them for `pz_import_dataset`.
        self._sidecars_ensured = False
        self._manifest_warnings = set()
        # `or` (not `is None`): an empty list is the same "nothing configured" as an unset
        # field, and importing a source with no project would silently produce nothing.
        self.projects = tuple(
            int(p) for p in (self.ecotaxa_projects or tara_pacific_layout.SOURCES[self.SOURCE_NAME]["projects"])
        )
        self.class_map = tara_pacific_layout.load_class_map(self.SOURCE_NAME, self.CLASSES_TSV)

    # --- Sidecars: the per-object manifests, needed on EVERY run ----------------------

    def sidecar_targets(self) -> list[tuple[str, str]]:
        """The manifests (fetched) and the committed class map (bundled).

        A manifest is listed by the route :meth:`ensure_sidecars` takes for it: its pinned
        copy in the backup when a backup is in use and holds one, its EcoTaxa project
        endpoint otherwise. Beside a pinned copy the endpoint is not listed: it is that
        copy's fallback (:meth:`backup_fallback_targets`), probed only when the backup
        cannot serve the manifest.
        """
        manifests = []
        for project_id in self.projects:
            entry = self._pinned_manifest(project_id)
            manifests.append(("url", ecotaxa_client.project_url(project_id)) if entry is None else self.backup_target(entry))
        return [*manifests, ("bundled", str(self.CLASSES_TSV))]

    def missing_sidecars(self) -> list[Path]:
        """Manifests not on disk — what a run has to fetch, whichever route serves them.

        A manifest that is on disk but is not the file the backup pins is NOT listed.
        Under an imagefolder that was built from it a run keeps it and fetches nothing
        (:meth:`_manifest_from_backup`). Where no vignette is on disk yet the run does
        replace it, when the backup can serve the pinned one; but that run builds the
        whole source, and the pre-flight probes every target of a source that is going
        to be built, this manifest's among them. And it is the manifest a run goes on
        with while the backup is out of reach, which is the lasting state of anyone
        without access to it. Listed, it would make every one of their runs a fetcher of
        this source: the pre-flight would probe EcoTaxa for a file the run does not
        need, and an EcoTaxa outage would stop a build that asks EcoTaxa nothing.
        """
        return [path for path in manifest_paths(self.manifests_dir, self.projects) if not path.exists()]

    def ensure_sidecars(self) -> dict[str, Path]:
        """Fetch the missing manifests into ``manifests_dir``; return every sidecar path.

        The committed class map is checked first: it is not downloadable, so its absence is
        a broken checkout that no fetch can repair. A manifest already on disk is REUSED —
        re-paging a million objects to learn what a file already says is pure cost — unless
        ``force_download`` is set, which is what ``pz_planktonzilla refresh=redownload``
        passes down.

        With a backup in use a manifest is first settled against its pin
        (:meth:`_manifest_from_backup`): a missing one comes from the backup, and one on
        disk is kept unless nothing was built from it yet or ``force_download`` is set.
        EcoTaxa is paged, by the rule above, only for one the backup cannot settle, and
        what it serves is installed with the same care for the imagefolder
        (:meth:`_install_paged_manifest`).

        Raises:
            FileNotFoundError: If the committed class map is missing.
            RuntimeError: If a manifest cannot be fetched, naming every project, its URL
                and its destination; under ``raw_files_from=backup_only``, if the backup
                cannot serve one, naming the file, the reason and the remedy.
        """
        classes_tsv = Path(self.CLASSES_TSV)
        if not classes_tsv.exists():
            raise FileNotFoundError(
                f"«{self.SOURCE_NAME}» needs the committed class map {classes_tsv}, which is not on disk. It ships "
                f"with the package: restore it with `git checkout -- {classes_tsv}`."
            )

        sidecars: dict[str, Path] = {classes_tsv.name: classes_tsv}
        with requests.Session() as session:
            for project_id, path in zip(self.projects, manifest_paths(self.manifests_dir, self.projects)):
                if self._manifest_from_backup(project_id, path):
                    sidecars[path.name] = path
                    continue
                if path.exists() and not self.force_download:
                    logger.info(f"Reusing EcoTaxa manifest «{path}» ({project_id}).")
                    sidecars[path.name] = path
                    continue
                logger.info(f"Fetching the EcoTaxa manifest of project {project_id} into «{path}».")
                try:
                    rows = ecotaxa_client.fetch_project_manifest(
                        project_id,
                        session=session,
                        user_agent=self.http_user_agent,
                        window_size=self.ecotaxa_window_size,
                        # NOT http_timeout: that is 3600, for streaming whole archives.
                        # See ecotaxa_manifest_timeout on the dataclass.
                        timeout=self.ecotaxa_manifest_timeout,
                        retries=self.max_download_retries,
                        show_progress=self.show_progress,
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"«{self.SOURCE_NAME}» could not obtain the EcoTaxa manifest of project {project_id}: "
                        f"{type(e).__name__}: {e}\n" + self.sidecar_instructions()
                    ) from e
                if self.backup is None:
                    ecotaxa_client.write_manifest(rows, path)
                else:
                    self._install_paged_manifest(project_id, rows, path)
                sidecars[path.name] = path
        self._sidecars_ensured = True
        return sidecars

    def _install_paged_manifest(self, project_id: int, rows, path: Path) -> None:
        """Write the manifest EcoTaxa has just paged, with a backup in use, minding the imagefolder.

        Reached when the backup holds no copy of this manifest or could not serve it,
        and held to the rule the backup's own copy is held to
        (:meth:`_manifest_from_backup`): no manifest takes its place under vignettes
        that another one laid out, and none is installed under vignettes without a word.

        Whether the page IS another manifest is only known once it is written. So,
        over a manifest that an imagefolder was laid out from, it is written beside it
        and compared: the same bytes change nothing, and other bytes take the manifest's
        place only after the imagefolder is removed.
        """
        held = self._holds_vignettes()
        if not (held and path.is_file()):
            ecotaxa_client.write_manifest(rows, path)
            if held:
                self._warn_taken_for_the_one_laid_out_from(project_id, path)
            return
        staged = ecotaxa_client.write_manifest(rows, _part_path(path))
        try:
            same = staged.stat().st_size == path.stat().st_size
            same = same and source_backup.file_sha256(staged) == source_backup.file_sha256(path)
            if not same:
                self._remove_imagefolder_laid_out_from(project_id, path, "the one EcoTaxa serves now")
                os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)

    def _remove_imagefolder_laid_out_from(self, project_id: int, path: Path, successor: str) -> None:
        """Remove the imagefolder that was laid out from the manifest at ``path``, before ``successor`` replaces that manifest.

        Only a forced download replaces a manifest that vignettes were laid out from.
        ``pz_planktonzilla refresh=redownload`` removes the imagefolder as well, but at
        the source's turn, and it has replaced the manifests of EVERY selected source
        before the first import: a run that stopped in between left a new manifest
        under an old imagefolder. The next run took that imagefolder for complete (it
        is judged by a count) and joined its vignettes to rows that were not theirs,
        with nothing to show for it.

        BEFORE, never after: a run that dies between the two then leaves the old
        manifest without an imagefolder, which the next run simply builds. And not
        ``ignore_errors``: an imagefolder that cannot be removed must stop the
        replacement.
        """
        logger.warning(
            f"«{self.SOURCE_NAME}»: removing the imagefolder «{self.imagefolder_dir}». It was laid out from the EcoTaxa "
            f"manifest «{path}» ({project_id}), which a forced download is replacing with {successor}. It is removed so "
            "that no later run joins its vignettes to the rows of another manifest; the build lays it out again from "
            "the new one."
        )
        shutil.rmtree(self.imagefolder_dir)

    def _warn_taken_for_the_one_laid_out_from(self, project_id: int, path: Path) -> None:
        """Say that the manifest just installed at ``path`` stands in for one that vignettes were laid out from.

        The imagefolder holds vignettes and their manifest is gone: the manifests
        directory was deleted (:meth:`sidecar_instructions` itself says how to force a
        re-fetch), or an imagefolder was copied here without it. Nothing is removed,
        because the installed manifest may well be that very file, and the vignettes
        may be days of a vault walk. But which manifest laid them out is not known
        any more, and a run that reuses them has to say that it assumes.
        """
        logger.warning(
            f"«{self.SOURCE_NAME}»: the imagefolder «{self.imagefolder_dir}» holds vignettes, and the manifest of EcoTaxa "
            f"project {project_id} they were laid out from is no longer on disk. The one just installed at «{path}» is "
            "taken to be it. If the imagefolder was built from another manifest (one EcoTaxa served at another date), "
            "objects may sit under a class this manifest no longer gives them: where that matters, delete the "
            "imagefolder and re-run."
        )

    def _warn_once(self, key: tuple, warning: str, afterwards: str) -> None:
        """Log ``warning`` the first time this importer has it to say, and ``afterwards`` at INFO from then on.

        For what the manifest rule warns of while it KEEPS a manifest: that is as true,
        and no newer, the second time one run settles the manifests, and said twice the
        seven manifests of the four sources are fourteen warnings where a run has seven
        things to say. ``key`` is the warning and its project.
        """
        if key in self._manifest_warnings:
            logger.info(afterwards)
            return
        self._manifest_warnings.add(key)
        logger.warning(warning)

    def _pinned_manifest(self, project_id: int) -> Optional[source_backup.BackupEntry]:
        """The backup's copy of one project's manifest; None when the pins hold none, or no backup is in use."""
        return None if self.backup is None else self.backup.named(manifest_name(project_id))

    def _holds_vignettes(self) -> bool:
        """Whether the imagefolder holds a vignette at all, that is, whether a manifest on disk was built from.

        Asked of the files rather than of the directory: a first build that was
        interrupted before its first vignette leaves the class directories behind,
        empty, and nothing was laid out from its manifest yet. The walk stops at the
        first vignette, so it is only as long as the directory tree where there is none.
        """
        suffix = tara_pacific_layout.IMAGE_SUFFIX
        return self.imagefolder_dir.is_dir() and any(self.imagefolder_dir.rglob(f"*{suffix}"))

    def _manifest_from_backup(self, project_id: int, path: Path) -> bool:
        """Settle one project's manifest against its pin; False when EcoTaxa has to be asked as without a backup.

        The manifest is a pinned raw file, and it is the companion of the imagefolder
        that was laid out from it. Both decide what becomes of the file at ``path``:

          * it is kept when it IS the pinned file, whatever ``force_download`` says:
            paging it again, or fetching it again, could only bring the bytes that are
            already there;
          * when it is another manifest (one an earlier run paged from EcoTaxa) and the
            imagefolder holds vignettes, it is kept as well, with a warning. Those
            vignettes were placed by it, the imagefolder is judged complete by its count
            and the metadata step reads every row's metadata from it: the pinned manifest in
            its place would leave objects under the class dir it no longer gives them,
            and others without the metadata it no longer lists, with nothing to show
            for it. ``force_download`` (which ``refresh=redownload`` passes down)
            replaces it all the same, and the two change together HERE: the
            imagefolder is removed, with a warning, before the backup's copy takes
            the manifest's place (:meth:`_remove_imagefolder_laid_out_from`).
            ``pz_planktonzilla`` would remove it only at the source's turn, after it
            has settled the manifests of every selected source;
          * otherwise (absent, or another manifest that nothing was built from yet) the
            backup's copy is installed, so that the build imports the objects the shards
            were packed for, with the metadata every other build reads. Installed where
            there was no manifest, under an imagefolder that holds vignettes all the
            same, it is said to be taken for the one they were laid out from;
          * when the backup cannot serve that copy, a manifest on disk is kept, and said
            not to be the pinned one, because the vignettes it names beyond the shards
            will each cost a request to the vault. Only an absent one, or
            ``force_download``, is left for EcoTaxa (False).

        What is said about a manifest that is KEPT is a warning the first time this
        importer says it and one line at INFO after that (:meth:`_warn_once`).

        False as well without a backup in use and for a project the pins do not hold.

        Raises:
            RuntimeError: Under ``raw_files_from=backup_only``, for a manifest the pins
                do not hold, and for one the backup is asked for and cannot serve.
        """
        if self.backup is None:
            return False
        backup_only = self.raw_files_from == "backup_only"
        remedy = (
            "Set raw_files_from=backup to let EcoTaxa serve what the backup cannot, or raw_files_from=origin to skip "
            "the backup."
        )
        entry = self._pinned_manifest(project_id)
        if entry is None:
            if backup_only:
                raise RuntimeError(
                    f"«{self.SOURCE_NAME}»: the manifest of EcoTaxa project {project_id} ({manifest_name(project_id)}) is "
                    f"not in the backup pins ({self.backup.description}), and raw_files_from=backup_only forbids paging "
                    f"it from EcoTaxa. {remedy}"
                )
            # "or from its copy on disk": the caller reuses a manifest it finds, and says which it did.
            self._say_not_pinned(
                f"the manifest of EcoTaxa project {project_id} ({manifest_name(project_id)})",
                "EcoTaxa, or from its copy on disk",
            )
            return False

        # The size settles nearly every manifest that is not the pinned one; only one of
        # the pinned size is read through, to be hashed.
        problem = source_backup.pin_problem(path, entry) if path.is_file() else "it is not on disk"
        if problem is None:
            self._explain_refresh()
            logger.info(f"Reusing EcoTaxa manifest «{path}» ({project_id}): it is the file the backup pins.")
            return True

        if path.is_file() and not self.force_download and self._holds_vignettes():
            # Before the backup is asked for anything: this answer does not depend on
            # what it can serve, so a run that reuses its imagefolder stays offline. For
            # the same reason the message cannot know whether this account is let into
            # the gated backup, and is written for both: it tells nobody to delete an
            # imagefolder, which for an account without access is every vignette to
            # fetch from the vault again, to end where it started. The command it names
            # selects this source alone: run as printed without `sources=`, it would
            # remove and rebuild the imagefolder of every source in the registry.
            rebuild = f"pz_planktonzilla base=local 'sources=[{self.SOURCE_NAME}]' refresh=redownload"
            if backup_only:
                without_access = (
                    "stops with an error before it replaces this manifest or removes that imagefolder, because "
                    "raw_files_from=backup_only forbids EcoTaxa and its vault"
                )
            else:
                without_access = (
                    "fetches every vignette from the EcoTaxa vault again, one request each, and ends with a manifest "
                    "paged from EcoTaxa, which need not be the pinned file either"
                )
            self._warn_once(
                ("kept under its imagefolder", project_id),
                f"«{self.SOURCE_NAME}»: the EcoTaxa manifest «{path}» ({project_id}) is not the file the backup "
                f"{self.backup.description} pins ({problem}). It is kept, because the imagefolder «{self.imagefolder_dir}» "
                "was laid out from it: this source is imported as that manifest lists it, not as the backup does. "
                "Nothing needs doing. An account with access to the backup can rebuild the source from the pinned "
                f"manifest and the backup's shards with `{rebuild}`. Without that access the same command "
                f"{without_access}. Setting raw_files_from=origin ends this comparison.",
                f"Reusing EcoTaxa manifest «{path}» ({project_id}): it is not the file the backup pins, and is kept "
                "under the imagefolder that was laid out from it.",
            )
            return True

        copy = self.fetch_from_backup(entry)
        if copy is not None:
            try:
                # The pin says WHICH bytes these are, not that this code can read them:
                # a manifest written with another field list must not replace one that
                # works, nor be found unreadable hours later, in the middle of a build.
                ecotaxa_client.read_manifest(copy)
            except (ValueError, csv.Error) as e:
                unreadable = (
                    f"«{entry.path}» of the backup {self.backup.description} is not a manifest this importer can read "
                    f"({type(e).__name__}: {e})."
                )
                if backup_only:
                    raise RuntimeError(
                        f"«{self.SOURCE_NAME}»: {unreadable} raw_files_from=backup_only forbids paging it from EcoTaxa. "
                        f"{remedy}"
                    ) from e
                logger.warning(f"{unreadable} It is not installed as the manifest of project {project_id}.")
                copy = None
        if copy is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            replaced = path.is_file()
            held = self._holds_vignettes()
            if replaced and held:
                # Other bytes for certain: the copy is the pinned file and `problem` is why the one on disk is not.
                self._remove_imagefolder_laid_out_from(project_id, path, f"the copy the backup {self.backup.description} pins")
            _copy_atomically(Path(copy), path)
            if replaced:
                logger.info(
                    f"Replaced the EcoTaxa manifest «{path}» ({project_id}) with the copy the backup "
                    f"{self.backup.description} pins: the one on disk was not that file ({problem})."
                )
            else:
                logger.info(
                    f"Took the EcoTaxa manifest of project {project_id} from the backup {self.backup.description} "
                    f"into «{path}»."
                )
                if held:
                    self._warn_taken_for_the_one_laid_out_from(project_id, path)
            return True

        if path.is_file() and not self.force_download:
            self._warn_once(
                ("kept, the backup not serving", project_id),
                f"«{self.SOURCE_NAME}»: the backup could not serve the manifest of EcoTaxa project {project_id}, so the "
                f"one at «{path}» is kept although it is not the file the backup pins ({problem}). The vignettes it "
                "names that the backup's shards do not hold are fetched from the EcoTaxa vault, one request each.",
                f"Reusing EcoTaxa manifest «{path}» ({project_id}): it is not the file the backup pins, and is kept "
                "because the backup could not serve that one.",
            )
            return True
        return False

    def sidecar_instructions(self) -> str:
        """What a human needs in order to unblock a failed manifest fetch."""
        lines = [
            f"«{self.human_readable_name or self.SOURCE_NAME}» reads its per-object manifest from the public EcoTaxa "
            "API — there is no archive to download by hand, because the SEANOE deposit holds metadata only:"
        ]
        for project_id, path in zip(self.projects, manifest_paths(self.manifests_dir, self.projects)):
            lines.append(f"  - project {project_id}: {ecotaxa_client.query_url(project_id)} -> {path}")
        lines.append(
            "Check https://ecotaxa.obs-vlfr.fr is reachable and that the projects are still public, then re-run. "
            "A manifest already on disk is reused; delete it to force a re-fetch."
        )
        return "\n".join(lines)

    # --- The vignette shards of the backup, as the pre-flight sees them ---------------

    def _shards(self) -> list[source_backup.BackupEntry]:
        """The tar shards that hold this source's vignettes, in name order; none without a backup in use.

        The packer cuts the sorted vault paths into consecutive shards and numbers them in
        their names, so name order is the order they were written in. Nothing depends on
        it but the log, which then reads the same on every run.
        """
        if self.backup is None:
            return []
        return sorted(self.backup.for_route(source_backup.SHARD_ROUTE), key=lambda entry: entry.name)

    def download_targets(self) -> list[tuple[str, str]]:
        """The vignette shards of the backup, then the sidecars.

        Without a backup in use there is no archive of any kind and the list is the
        sidecars alone, as it always was: the vault is walked one vignette at a time,
        which no single target stands for. With one, the shards ARE what the run
        downloads (gigabytes of them), so they are listed like any other source's
        archives: probed, and counted towards the disk estimate.
        """
        return [self.backup_target(entry) for entry in self._shards()] + super().download_targets()

    def backup_fallback_targets(self, entry: source_backup.BackupEntry) -> list[tuple[str, str]]:
        """A manifest falls back to its EcoTaxa project, which one probe can stand for; a shard to nothing a probe can.

        The fallback of a shard is the vault walk: one request for each vignette it
        holds. Probing one of them would say nothing about the next 300,000, so there is
        no target, and :meth:`backup_fallback_note` says what the run does.
        """
        if entry.route == source_backup.SHARD_ROUTE:
            return []
        for project_id in self.projects:
            if entry.name == manifest_name(project_id):
                return [("url", ecotaxa_client.project_url(project_id))]
        return super().backup_fallback_targets(entry)

    def backup_fallback_note(self, entry: source_backup.BackupEntry) -> Optional[str]:
        """What a run does about a shard the backup cannot serve: the vault, vignette by vignette."""
        if entry.route == source_backup.SHARD_ROUTE:
            return "a real run fetches the vignettes it holds from the EcoTaxa vault instead, one request each"
        return super().backup_fallback_note(entry)

    # --- Lifecycle --------------------------------------------------------------------

    def _download_and_extract(self):
        """Nothing to download: this source has no archive.

        The base implementation raises when ``download_uris`` is empty, which is the right
        answer for an archive-backed source and the wrong one here. ``extracted_dirs`` is
        pointed at the manifests directory so the base class's "extraction failed" guard
        sees a real path, and so a reader of a log can tell what stood in for the archive.

        The shards of the backup are not fetched here either. ``_prepare_imagefolder``
        asks for each one only while a vignette is still wanted, so a build that resumes
        with everything on disk downloads none of them.

        What this step does obtain is a manifest the import still lacks. It is the
        step ``import_dataset()`` runs before ``_prepare_imagefolder`` reads them, and
        ``pz_import_dataset`` runs nothing but ``import_dataset()``: without this, that
        entry point failed on a fresh ``data_dir`` for a manifest nothing had asked
        for. ``pz_planktonzilla`` has called :meth:`ensure_sidecars` on this importer
        by then, so nothing is done twice:

          * with a backup in use the manifests are settled against their pins once per
            importer, here unless that has happened;
          * without one, :meth:`ensure_sidecars` is called only for a manifest that is
            MISSING. With its manifests on disk such an import asks, writes and logs
            what it always did, under ``force_download`` too.
        """
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.extracted_dirs = str(self.manifests_dir)
        if self.backup is None:
            logger.info(
                f"«{self.SOURCE_NAME}» has no archive: its images come one per object from the EcoTaxa vault, "
                f"driven by the manifests in «{self.manifests_dir}»."
            )
            if self.missing_sidecars():
                self.ensure_sidecars()
        else:
            logger.info(
                f"«{self.SOURCE_NAME}» has no archive to extract: its images are read out of the {len(self._shards())} "
                f"tar shard(s) of the backup {self.backup.description}, driven by the manifests in "
                f"«{self.manifests_dir}»."
            )
            if not self._sidecars_ensured:
                self.ensure_sidecars()

    def load_manifest(self) -> list[dict]:
        """Every object of this source, in project order then object-id order.

        Raises:
            FileNotFoundError: If a manifest is absent. ``ensure_sidecars`` obtains them:
                ``pz_planktonzilla`` calls it for every source before anything reads a
                manifest, and ``import_dataset()`` obtains what is still missing in
                ``_download_and_extract``, before it lays out the images. So this is
                the answer to a caller that reads a manifest before either has run
                (:meth:`imagefolder_is_complete` takes it for "not complete").
        """
        rows: list[dict] = []
        for project_id, path in zip(self.projects, manifest_paths(self.manifests_dir, self.projects)):
            if not path.exists():
                raise FileNotFoundError(
                    f"«{self.SOURCE_NAME}» is missing the manifest of EcoTaxa project {project_id} at «{path}».\n"
                    + self.sidecar_instructions()
                )
            rows.extend(ecotaxa_client.read_manifest(path))
        return rows

    def expected_image_count(self) -> int:
        """How many vignettes a finished imagefolder holds, per the manifest.

        Counts exactly the rows :meth:`_prepare_imagefolder` turns into a fetch: an object
        whose taxon is in the committed class map AND that carries an image. Rows it skips
        are excluded, so a complete import really does reach this number.
        """
        rows = self.load_manifest()
        return sum(1 for row in rows if self.class_map.get(row["classif_id"]) is not None and row["img_file_name"])

    def imagefolder_is_complete(self) -> bool:
        """True only when the imagefolder holds every vignette the manifest names.

        The base class answers "is the directory non-empty?", which is the right question
        for a source whose imagefolder is written in one pass out of an extracted archive.
        It is the WRONG question here. This imagefolder is filled one HTTP fetch at a time
        over hours, so an interrupted run leaves it non-empty and PARTIAL — and under the
        inherited answer the pipeline reused that fraction as though it were the finished
        source, carrying it into the consolidated dataset (and, with ``push_to_hub``, onto
        the Hub) labelled as the whole deposit.

        So the question is asked with a count instead. Both sides are cheap relative to the
        fetch they gate: the manifest is a local TSV read, and the images are a directory
        walk. ``ecotaxa_max_missing_images`` is honoured, so vignettes that are permanently
        gone upstream do not make every future run re-walk the whole source.

        Never raises: a missing manifest (the state before ``ensure_sidecars`` has run)
        means "not complete", which is the answer that makes the caller build.
        """
        if is_dir_empty(self.imagefolder_dir):
            return False
        try:
            expected = self.expected_image_count()
        except (FileNotFoundError, ValueError) as e:
            logger.info(f"«{self.SOURCE_NAME}» cannot count its manifest yet ({type(e).__name__}); treating as incomplete.")
            return False

        present = sum(1 for _ in self.imagefolder_dir.rglob(f"*{tara_pacific_layout.IMAGE_SUFFIX}"))
        if present + self.ecotaxa_max_missing_images >= expected:
            return True

        logger.warning(
            f"«{self.SOURCE_NAME}» imagefolder «{self.imagefolder_dir}» holds {present} of the {expected} vignette(s) "
            f"its manifest names — an earlier run was interrupted. Resuming the fetch; nothing already on disk is "
            "re-downloaded. Raise dataset_import.ecotaxa_max_missing_images if the remainder is permanently gone "
            "upstream."
        )
        return False

    def _prepare_imagefolder(self):
        """Fetch one vignette per manifest row into ``<class dir>/<objid>.jpg``.

        Resumable: a vignette already on disk is not re-fetched, so an interrupted run is
        finished by re-running rather than restarted. Rows whose ``classif_id`` is not in
        the committed class map, or that carry no image, are counted and reported but never
        guessed at — an object with no ``Raw_Labels`` row would land in the consolidated
        dataset with a null taxonomy.

        Without a backup in use every vignette is one request to the EcoTaxa vault. With
        one they are read out of the backup's tar shards, and the vault serves only what
        the shards could not (:meth:`_fetch_with_backup`).

        Raises:
            RuntimeError: If more than ``ecotaxa_max_missing_images`` vignettes could not
                be fetched after their retries. The remedy is to re-run: the fetch resumes.
                Under ``raw_files_from=backup_only``, if a shard cannot be had from the
                backup, or more vignettes than that are in none of them; a re-run does
                not help there, and the message names what does.
        """
        rows = self.load_manifest()
        logger.info(f"«{self.SOURCE_NAME}» manifest: {len(rows)} object(s) across project(s) {list(self.projects)}.")

        renamed, unknown = tara_pacific_layout.reconcile_display_names(rows, self.class_map)
        if renamed:
            shown = ", ".join(f"{taxon}: «{self.class_map[taxon]}» -> «{live}»" for taxon, live in sorted(renamed.items())[:5])
            logger.warning(
                f"EcoTaxa has renamed {len(renamed)} taxon/taxa since {Path(self.CLASSES_TSV).name} was frozen "
                f"({shown}). The committed spelling is kept, so no Raw_Labels join key moves."
            )

        # (img_file_name, destination) of every object that is imported: the vault path
        # says where its vignette comes from, on either route, and the destination is
        # built from the committed class map and the object id alone.
        vignettes, skipped_unknown, skipped_no_image = [], 0, 0
        for row in rows:
            class_dir = self.class_map.get(row["classif_id"])
            if class_dir is None:
                skipped_unknown += 1
                continue
            file_name = row["img_file_name"]
            if not file_name:
                skipped_no_image += 1
                continue
            destination = self.imagefolder_dir / class_dir / tara_pacific_layout.image_file_name(row["objid"])
            vignettes.append((file_name, destination))

        if skipped_unknown:
            shown = ", ".join(f"{taxon} («{name}»)" for taxon, name in sorted(unknown.items())[:5])
            logger.warning(
                f"{skipped_unknown} object(s) carry {len(unknown)} EcoTaxa taxon/taxa absent from "
                f"{Path(self.CLASSES_TSV).name} ({shown}); they are NOT imported, because they have no taxonomy row. "
                "Add them to the class map and to planktonzilla_taxonomy.csv to include them."
            )
        if skipped_no_image:
            logger.warning(f"{skipped_no_image} manifest row(s) name no image and are skipped.")

        # One directory per class up front, even for a class whose objects all failed:
        # the class set is then a function of the committed map, not of what the network
        # happened to serve. Empty ones are removed below so the loader never sees them.
        for class_dir in sorted(set(self.class_map.values())):
            (self.imagefolder_dir / class_dir).mkdir(parents=True, exist_ok=True)

        try:
            if self.backup is None:
                fetched, skipped, failures = self._fetch_from_vault(vignettes)
                logger.info(
                    f"«{self.SOURCE_NAME}»: {fetched} vignette(s) fetched, {skipped} already on disk, "
                    f"{len(failures)} failed, of {len(vignettes)} in «{self.imagefolder_dir}»."
                )
            else:
                failures = self._fetch_with_backup(vignettes)
        finally:
            # Also when the fetch raises, which under raw_files_from=backup_only it does
            # by design (a shard the backup cannot serve). Left behind, the empty
            # directories make the imagefolder look built to whoever asks if it holds
            # an entry: the plan of the next run no longer counts the source among those
            # it fetches, and the pre-flight does not probe it.
            for class_dir in sorted(set(self.class_map.values())):
                path = self.imagefolder_dir / class_dir
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()

        if len(failures) > self.ecotaxa_max_missing_images:
            head = "\n".join(f"  - {failure}" for failure in failures[:5])
            if self.raw_files_from == "backup_only":
                # No "re-run to resume" here: the shards are pinned, so the next run reads
                # the same members and misses the same vignettes.
                raise RuntimeError(
                    f"«{self.SOURCE_NAME}»: {len(failures)} vignette(s) named by the manifest are not in the backup's "
                    f"shards ({self.backup.description}), above the tolerated {self.ecotaxa_max_missing_images}. First "
                    f"ones:\n{head}\n"
                    "raw_files_from=backup_only forbids fetching them anywhere else. Set raw_files_from=backup to let "
                    "the EcoTaxa vault serve them, or raise dataset_import.ecotaxa_max_missing_images to accept a "
                    "persistent remainder."
                )
            raise RuntimeError(
                f"«{self.SOURCE_NAME}»: {len(failures)} vignette(s) could not be fetched, above the tolerated "
                f"{self.ecotaxa_max_missing_images}. First failures:\n{head}\n"
                "Re-run to resume — every vignette already on disk is skipped. Raise "
                "dataset_import.ecotaxa_max_missing_images to accept a persistent remainder."
            )

    def _fetch_from_vault(self, vignettes) -> tuple[int, int, list[str]]:
        """Fetch ``(img_file_name, destination)`` pairs from the EcoTaxa vault, one request each.

        Returns ``ecotaxa_client.download_vault_images``'s own answer: how many were
        fetched, how many it found on disk, and the failures.
        """
        jobs = [(ecotaxa_client.vault_url(file_name), destination) for file_name, destination in vignettes]
        with requests.Session() as session:
            return ecotaxa_client.download_vault_images(
                jobs,
                session=session,
                user_agent=self.http_user_agent,
                workers=self.ecotaxa_image_workers,
                # NOT http_timeout: at 3600 a hung connection parked one of the 8 workers
                # for an hour. See ecotaxa_image_timeout on the dataclass.
                timeout=self.ecotaxa_image_timeout,
                retries=self.max_download_retries,
                show_progress=self.show_progress,
                desc=f"{self.SOURCE_NAME} vignettes",
            )

    def _fetch_with_backup(self, vignettes) -> list[str]:
        """Take every vignette that is not on disk from the backup's shards, and the rest from the vault.

        A vignette is found in a shard under ``source_backup.shard_member_name`` of its
        vault path, the one definition the packer shares, so the wanted ones are indexed
        by that name and each shard is read once, front to back, with a dictionary lookup
        per member. Several objects may share one vault file: the index holds a list.

        What the shards leave over goes to the vault exactly as it does without a backup,
        after ONE warning that says how many requests that is and why. There are three
        ways to be left over: the shard that holds the vignette could not be had, the
        manifest is not the pinned one and names an object the backup never held, or the
        vault path is one no shard member can be named after. Under
        ``raw_files_from=backup_only`` nothing goes to the vault and the leftovers are
        this method's failures.

        Returns:
            The failures, for ``ecotaxa_max_missing_images`` to judge.

        Raises:
            RuntimeError: Under ``raw_files_from=backup_only``, when the backup cannot
                serve a shard that is still needed (from :meth:`_unpack_shards`).
        """
        wanted: dict[str, list[tuple[str, Path]]] = {}
        leftover, on_disk = [], 0
        for vignette in vignettes:
            file_name, destination = vignette
            # The one look at the disk each vignette gets: 1.58 million of them for the
            # largest source, so nothing below asks about a destination again.
            if destination.exists():
                on_disk += 1
                continue
            try:
                member = source_backup.shard_member_name(file_name)
            except ValueError:
                # The packer refuses such a path too, so no shard holds it.
                leftover.append(vignette)
                continue
            wanted.setdefault(member, []).append(vignette)

        from_backup, given_up = self._unpack_shards(wanted) if wanted else (0, [])
        leftover += [vignette for sharing in wanted.values() for vignette in sharing]

        from_vault, failures = 0, []
        if leftover and self.raw_files_from == "backup_only":
            failures = [f"{file_name} (object {destination.stem})" for file_name, destination in leftover]
        elif leftover:
            if given_up:
                # One reason, said once, is the usual case: a repo this account is not
                # let into refuses every shard in the same long sentence.
                shards_by_reason: dict[str, list[str]] = {}
                for name, reason in given_up:
                    shards_by_reason.setdefault(reason, []).append(f"«{name}»")
                why = "The backup could not serve " + "; ".join(
                    f"{', '.join(names)} ({reason})" for reason, names in shards_by_reason.items()
                )
            else:
                why = f"They are in none of the shards of the backup {self.backup.description}"
            logger.warning(
                f"«{self.SOURCE_NAME}»: {len(leftover)} vignette(s) are fetched from the EcoTaxa vault, one request "
                f"each. {why}."
            )
            from_vault, already, failures = self._fetch_from_vault(leftover)
            on_disk += already

        logger.info(
            f"«{self.SOURCE_NAME}»: {from_backup} vignette(s) from the backup, {from_vault} from the EcoTaxa vault, "
            f"{on_disk} already on disk, {len(failures)} failed, of {len(vignettes)} in «{self.imagefolder_dir}»."
        )
        return failures

    def _unpack_shards(self, wanted: dict) -> tuple[int, list[tuple[str, str]]]:
        """Write the ``wanted`` vignettes out of the shards, removing from ``wanted`` each one that was written.

        Each shard is asked for only while something is still wanted, and is given up on
        its own: the next one is asked for whatever became of this one, since an outage
        that cost one shard may be over by the next. The fetch is PATIENT, because the
        other way to obtain what a shard holds is one request per vignette, 300,000 and
        more of them.

        Returns:
            ``(vignettes written, [(shard name, why the backup could not serve it)])``.

        Raises:
            RuntimeError: Under ``raw_files_from=backup_only``, for a shard the backup
                cannot serve or that is no tar: one error that names the file, the
                reason and the remedy, not 300,000 vignettes reported as failed.
        """
        from_backup, given_up = 0, []
        with tqdm(
            total=sum(len(sharing) for sharing in wanted.values()),
            desc=f"{self.SOURCE_NAME} vignettes (backup)",
            unit="img",
            leave=False,
            disable=not self.show_progress,
        ) as progress:
            for shard in self._shards():
                if not wanted:
                    break
                path, error = self._try_backup(shard, patient=True)
                if path is None:
                    given_up.append((shard.name, error.reason))
                    continue
                written, problem = self._unpack_shard(path, wanted, progress)
                from_backup += written
                if problem is None:
                    continue
                if self.raw_files_from == "backup_only":
                    raise RuntimeError(
                        f"«{self.SOURCE_NAME}»: «{shard.path}» of the backup {self.backup.description} {problem}. "
                        "raw_files_from=backup_only forbids fetching its vignettes from the EcoTaxa vault. Set "
                        "raw_files_from=backup to let the vault serve what the backup cannot, or raw_files_from=origin "
                        "to skip the backup."
                    )
                given_up.append((shard.name, problem))
        return from_backup, given_up

    def _unpack_shard(self, path, wanted: dict, progress) -> tuple[int, Optional[str]]:
        """One pass over the shard at ``path``: write each wanted member to its destination(s).

        A member's name is looked up in ``wanted`` and is never anything else: every
        path written to comes from the manifest and the committed class map. Members
        nobody wants are skipped unread; they are the vignettes of objects whose taxon is
        not imported, and of the ones already on disk. The pass stops as soon as nothing
        is wanted any more.

        Returns:
            ``(vignettes written, why the shard could not be read to its end)``, the
            second None for a shard that was read as far as it was needed. A file that
            is no tar, or stops short of one or of a member, is reported that way
            rather than raised: its bytes are the pinned ones, so reading it again
            would end the same, and whatever it held is still obtainable from the vault.
            The pass ends there; what it wrote before stays written.
        """
        written = 0
        try:
            with closing(source_backup.iter_shard_files(path)) as members:
                for name, size, stream in members:
                    sharing = wanted.get(name)
                    if sharing is None:
                        continue
                    first, *others = [destination for _, destination in sharing]
                    _write_member(stream, size, first)
                    for other in others:
                        _copy_atomically(first, other)
                    del wanted[name]
                    written += len(sharing)
                    progress.update(len(sharing))
                    if not wanted:
                        break
        except tarfile.TarError as e:
            return written, f"could not be read as a tar shard ({type(e).__name__}: {e})"
        return written, None


class TaraPacificBongoDatasetImporter(TaraPacificDatasetImporter):
    """Bongo net + FlowCam micro-plankton (SEANOE 10.17882/102694; EcoTaxa 11370, 11369)."""

    SOURCE_NAME = "tara_pacific_bongo"


class TaraPacificDeckNetDatasetImporter(TaraPacificDatasetImporter):
    """Deck net + FlowCam micro-plankton (SEANOE 10.17882/102697; EcoTaxa 11353, 11341).

    The largest of the four (1.58 M objects) and the one whose SEANOE archive is unusable:
    ``.../102697/data/114288.zip`` is served complete but is internally corrupt (its
    central directory overshoots the file by exactly 4 000 000 bytes). Nothing here reads
    it — the images come from EcoTaxa either way.
    """

    SOURCE_NAME = "tara_pacific_decknet"


class TaraPacificHSNDatasetImporter(TaraPacificDatasetImporter):
    """High-Speed Net + ZooScan meso-plankton (SEANOE 10.17882/102336; EcoTaxa 11292)."""

    SOURCE_NAME = "tara_pacific_hsn"


class TaraPacificMantaDatasetImporter(TaraPacificDatasetImporter):
    """Manta net + ZooScan meso-plankton AND microplastics (SEANOE 10.17882/102537).

    The only source in the registry whose label space includes anthropogenic microplastic
    classes (``fiber<plastic``, ``film``, ``fragment``, ``pellet``, ``polystyrene``),
    which come from the separate EcoTaxa plastics project 1345 alongside the plankton
    project 1344.
    """

    SOURCE_NAME = "tara_pacific_manta"
