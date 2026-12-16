def test_native_configs_are_public_and_keep_serialization_names():
    from olmo_core.config import Config
    from olmo_core.data.multimodal import (
        MultimodalMixtureConfig,
        MultimodalSourceConfig,
        PretrainingReplayConfig,
    )
    from olmo_core.data.tokenizer import TokenizerConfig

    configs = [
        MultimodalMixtureConfig(tokenizer=TokenizerConfig.dolma2()),
        MultimodalSourceConfig(dataset=PretrainingReplayConfig(checkpoint="/unused")),
        PretrainingReplayConfig(checkpoint="/unused"),
    ]
    for config in configs:
        saved = config.as_config_dict()
        assert (
            saved[Config.CLASS_NAME_FIELD] == f"{type(config).__module__}.{type(config).__name__}"
        )
        assert Config.from_dict(saved) == config


def test_star_import_preserves_target_and_native_dataset_exports():
    import olmo_core.data.multimodal as package
    from olmo_core.data.multimodal.pixmo_points import PixMoPointsDatasetConfig
    from olmo_core.data.multimodal.pretraining_replay import PretrainingReplayConfig
    from olmo_core.data.multimodal.tulu import Tulu4DatasetConfig

    namespace: dict = {}
    exec("from olmo_core.data.multimodal import *", namespace)
    assert all(name in namespace for name in package.__all__)
    for cls in (Tulu4DatasetConfig, PixMoPointsDatasetConfig, PretrainingReplayConfig):
        assert namespace[cls.__name__] is cls
