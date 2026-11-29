"""Compatibility entry point for SAC solar-tracker training and evaluation."""

if __package__:
    from .sac_tracker.config import (
        CLEAR_SKY_COLUMN_ALIASES,
        DEFAULT_DATA_PATH,
        DEFAULT_DHI_MODEL_PATH,
        DEFAULT_DNI_MODEL_PATH,
        DEFAULT_OUTPUT_DIR,
        IRRADIANCE_STATE_COLUMNS,
        IOT_STATE_COLUMNS,
        PANEL_STATE_COLUMNS,
        PROJECT_ROOT,
        STATE_COLUMN_ALIASES,
        STATE_COLUMNS,
        TIMEZONE,
        XGBOOST_FEATURE_ALIASES,
        ObservationNormalizer,
        TrackerConfig,
    )
    from .sac_tracker.data import (
        chronological_day_split,
        daily_episodes,
        load_tracker_data,
    )
    from .sac_tracker.environment import (
        SolarTrackingEnv,
        calculate_poa_components,
        calculate_pv_output,
    )
    from .sac_tracker.evaluation import (
        evaluate_baselines,
        evaluate_sac,
        summarize_evaluation,
    )
    from .sac_tracker.train import main, train_and_evaluate
else:
    from sac_tracker.config import (
        CLEAR_SKY_COLUMN_ALIASES,
        DEFAULT_DATA_PATH,
        DEFAULT_DHI_MODEL_PATH,
        DEFAULT_DNI_MODEL_PATH,
        DEFAULT_OUTPUT_DIR,
        IRRADIANCE_STATE_COLUMNS,
        IOT_STATE_COLUMNS,
        PANEL_STATE_COLUMNS,
        PROJECT_ROOT,
        STATE_COLUMN_ALIASES,
        STATE_COLUMNS,
        TIMEZONE,
        XGBOOST_FEATURE_ALIASES,
        ObservationNormalizer,
        TrackerConfig,
    )
    from sac_tracker.data import (
        chronological_day_split,
        daily_episodes,
        load_tracker_data,
    )
    from sac_tracker.environment import (
        SolarTrackingEnv,
        calculate_poa_components,
        calculate_pv_output,
    )
    from sac_tracker.evaluation import (
        evaluate_baselines,
        evaluate_sac,
        summarize_evaluation,
    )
    from sac_tracker.train import main, train_and_evaluate


if __name__ == "__main__":
    main()
