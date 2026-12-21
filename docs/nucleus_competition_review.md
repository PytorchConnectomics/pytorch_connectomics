# Competitive nucleus growth

ABISS can use nucleus identities to prevent merges across distinct cells.
Configure the nucleus input in the ABISS chunk parameters. PyTC runs the
competition stage after watershed remapping and before agglomeration.

The stage needs a watershed manifest. For a local watershed, the chunk
runner records the ABISS build identity and parameter digest. For a remote
layer, set `WS_MANIFEST` to the existing manifest. A changed worker script
or executable changes the build identity even at the same Git revision.

Run `pytest tests/unit/test_abiss_chunk_executor.py` to check stage order
and manifest handling. The overlay tests in
`tests/unit/test_abiss_nucleus_competition.py` also use the scripts in an
external ABISS checkout selected by `PYTC_ABISS_HOME`.
