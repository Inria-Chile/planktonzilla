"""
(c) Inria

Reproduction of the paper *Planktonzilla: Multimodal dataset and models for understanding
plankton ecosystems* (arXiv:2606.00080).

The tables, figures and equations of the paper, its splits and its evaluation have a module here
and a sub-command of ``pz_paper`` (:mod:`planktonzilla.paper.cli`), except the three elements
listed at the end, which live with the code they belong to. ``docs/REPRODUCING_THE_PAPER.md`` maps
each element to its command, its output and the numbers it gives on the published dataset.

What the other modules refer to:

- :mod:`~planktonzilla.paper.constants` — the pinned revision of the published dataset, its
  sources, the held-out sources, the constants of the split and the models of the paper;
- :mod:`~planktonzilla.paper.reference` — the numbers the paper prints, to compare with;
- :mod:`~planktonzilla.paper.figures` — how a figure is written to a file, so that a rerun gives
  the same file;
- :mod:`~planktonzilla.paper.files` — how a file that a later run relies on is written, so that it
  is whole when it is there, and what is said of one that is not.

What is computed from metadata alone (no image is read):

- :mod:`~planktonzilla.paper.metadata` — the non-image columns of the published composite,
  from the pinned revision of the Hub repo;
- :mod:`~planktonzilla.paper.dataset_stats` — the counts of sections 2.1 and 2.2, Tables 1, 4
  and 8;
- :mod:`~planktonzilla.paper.diversity` — equations 1 to 5 and Figure 2;
- :mod:`~planktonzilla.paper.world_map` — Figure 1;
- :mod:`~planktonzilla.paper.taxonomy_tree` — Figure 3;
- :mod:`~planktonzilla.paper.splits` — the experimental datasets of section 3.1 as a manifest
  (which row goes to which split).

What needs the images, and for the models a GPU:

- :mod:`~planktonzilla.paper.experiment_data` — the manifest turned into the datasets that
  ``pz_train``, ``pz_train_clip`` and the evaluation read;
- :mod:`~planktonzilla.paper.inference` — predictions and image features of a CLIP model or a
  supervised classifier over a split;
- :mod:`~planktonzilla.paper.taxonomic_metrics` and :mod:`~planktonzilla.paper.simpleshot` —
  the per-rank Macro-F1 and the few-shot protocol;
- :mod:`~planktonzilla.paper.evaluation` — a model run over the evaluated splits and scored,
  or scored from arrays stored earlier;
- :mod:`~planktonzilla.paper.results` — Tables 2, 3 and 7 beside the paper's numbers;
- :mod:`~planktonzilla.paper.tsne` — Figure 4.

Three elements live outside this package, with the code they belong to: the build of the
composite from its fifteen sources (``pz_planktonzilla --config-name planktonzilla_paper``),
the lineages of section 2.1 derived again from WoRMS (``pz_worms_lineage``), and the training
runs of Tables 5 and 6 (``configs/clip_pretrain/paper_*.yaml``,
``configs/experiment/paper_supervised_*.yaml``).

Nothing here is imported by the training or dataset-build paths, and the plotting libraries
are imported inside the functions that draw, so importing this package costs nothing.
"""
