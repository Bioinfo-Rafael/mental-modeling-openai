from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
ex = import_module('experiments.17_commentary_LAG.commentary_experiment.execution')
batch = import_module('experiments.17_commentary_LAG.commentary_experiment.batch')
records = import_module('experiments.18_desicion_LAG.decision_experiment.dataset')
lag = import_module('experiments.13_LAG.lag_data.dataset')
foresight_dataset = import_module('experiments.20_foresight_LAG.foresight_experiment.dataset')


def run_directory(name):
    base = (HERE / 'results').resolve()
    path = (base / name).resolve()
    if path == base or not path.is_relative_to(base):
        raise ValueError('Run must be a subdirectory of results/')
    return path
