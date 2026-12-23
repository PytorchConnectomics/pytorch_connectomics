.. _Tutorials:

Run a tutorial
==============

Choose a dataset and follow its guide from the root of a PyTC checkout.
The guides show how to test a released checkpoint or train your own.

- :doc:`SNEMI3D <neuron/snemi3d>` segments neurons. Build ABISS, predict
  the segmentation, then use ``pytc-bench compare`` for a retrospective
  comparison with an explicit reference on the challenge crop.
- :doc:`EMNeuron <neuron/emneuron>` segments neurons in EM volumes from new
  sources with a general-purpose model.
- :doc:`Lucchi++ <mito/lucchi>` segments mitochondria. Its test command
  predicts a foreground mask and reports Jaccard in the same run.

Find a command
--------------

The guides contain runnable Bash examples. To see just one step, list the
available stages, then specify a stage name. These commands print text
without starting a job or downloading data.

.. code-block:: bash

   python scripts/tutorial.py snemi
   python scripts/tutorial.py snemi train
   python scripts/tutorial.py lucchi++ test

Give a stage to a coding agent
------------------------------

Add ``--prompt`` to print the selected command with instructions from
the `shared agent prompt <https://github.com/PytorchConnectomics/pytorch_connectomics/blob/master/prompts/RUN_TUTORIAL.md>`_.

.. code-block:: bash

   python scripts/tutorial.py snemi test --prompt

Paste the output into a coding agent in the same checkout. Include the
checkpoint path if you want to use your own model. For SNEMI3D, request
``score`` separately after the segmentation is fixed.

The `tutorial catalog <https://github.com/PytorchConnectomics/pytorch_connectomics/blob/master/tutorials/README.md>`_
lists all datasets. The command printer currently supports ``snemi``,
``emneuron`` and ``lucchi++``.
