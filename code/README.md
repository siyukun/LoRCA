# LoRCA code

[Training and inference](src/examples/training/control/cogvideox/i2v-control/) use CogVideoX-2B. Install the dependencies in [requirements.txt](requirements.txt) and prepare your own inputs with the [data preparation scripts](dataset_construction/). The launchers expect local training data in `datasets/train/` and a test manifest at `datasets/test/test.json`.

[Evaluation metrics](evaluation_metrics/) include Sketch-Region Color Error (SRCE). The [motion evaluation scripts](dynamics_protocol/) group clips by motion intensity.
