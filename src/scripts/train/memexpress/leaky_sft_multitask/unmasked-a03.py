import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import build
from olmo_core.internal.experiment import main
def build_experiment_config(context):
    return build(context,'unmasked-a03')
if __name__=="__main__": main(config_builder=build_experiment_config)
