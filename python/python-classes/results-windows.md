# Windows results, Python classes and dataclasses

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
Intel64 Family 6 Model 158 Stepping 10, GenuineIntel
```
exit code: 0

## Unit tests
```text
test_live_tracker (test_classes.TestComputation.test_live_tracker) ... ok
test_equality_and_metadata (test_classes.TestHand.test_equality_and_metadata) ... ok
test_mean_stdev_and_summary (test_classes.TestHand.test_mean_stdev_and_summary) ... ok
test_validation (test_classes.TestHand.test_validation) ... ok
test_details (test_classes.TestMeasurements.test_details) ... ok
test_equality_repr_and_config (test_classes.TestMeasurements.test_equality_repr_and_config) ... ok
test_factory_and_validation (test_classes.TestMeasurements.test_factory_and_validation) ... ok
test_hand_constants (test_classes.TestMeasurements.test_hand_constants) ... ok
test_memory (test_classes.TestMeasurements.test_memory) ... ok
test_tracker (test_classes.TestMeasurements.test_tracker) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.002s

OK
```
exit code: 0

## ruff check
```text
All checks passed!
```
exit code: 0

## hand_check.py
```text
{
  "scores": [
    0.72,
    0.74,
    0.76
  ],
  "mean": 0.74,
  "stdev": 0.02,
  "arithmetic": {
    "sum": 2.22,
    "squared_deviations": [
      0.0004,
      0.0,
      0.0004
    ],
    "sum_squared": 0.0008,
    "variance": 0.0004
  },
  "tracker_summary": {
    "linear": {
      "n": 3,
      "mean": 0.74,
      "stdev": 0.02
    }
  },
  "tracker_best": "linear",
  "equal_run": true,
  "equal_plain": false,
  "run_repr": "Run(model='tree', seed=0, score=0.8, metrics={'accuracy': 0.8}, tags=['baseline'])",
  "plain_repr_is_default": true,
  "run_hash": "unhashable",
  "config_frozen": true,
  "config_hash_equal": true,
  "config_dict_lookup": "value",
  "factory_tags": [
    [
      "added"
    ],
    []
  ],
  "metrics_distinct": true,
  "rejected": [
    {
      "args": [
        "",
        "0",
        "0.5"
      ],
      "message": "model must not be empty"
    },
    {
      "args": [
        "tree",
        "-1",
        "0.5"
      ],
      "message": "seed must be non-negative"
    },
    {
      "args": [
        "tree",
        "0",
        "1.2"
      ],
      "message": "score must be between 0 and 1"
    },
    {
      "args": [
        "tree",
        "0",
        "0.5",
        "{'accuracy': 1.5}"
      ],
      "message": "metric values must be between 0 and 1"
    }
  ],
  "valid": "Run(model='tree', seed=0, score=0.5, metrics={'accuracy': 0.5}, tags=[])",
  "signature": "(model: 'str', seed: 'int', score: 'float', metrics: 'dict[str, float]' = <factory>, tags: 'list[str]' = <factory>) -> None",
  "slots_no_dict": true
}
```
exit code: 0

## experiments.py
```text
lean {'plain': 96.0, 'dataclass': 96.0, 'slots': 56.0}
run_empty {'plain': 232.0, 'dataclass': 232.0, 'slots': 192.0}
run_metrics {'plain': 352.0, 'dataclass': 352.0, 'slots': 312.0}
run_full {'plain': 368.0, 'dataclass': 368.0, 'slots': 328.0}
equality {'dataclass_equal': True, 'dataclass_same_object': False, 'plain_equal': False, 'dataclass_repr': "Run(model='tree', seed=0, score=0.8, metrics={'accuracy': 0.8}, tags=['baseline'])", 'plain_repr': '<tracker_lab.PlainRun object at 0x0000023C5DBF3000>', 'plain_repr_is_default': True, 'run_hash': 'unhashable'}
details {'signature': "(model: 'str', seed: 'int', score: 'float', metrics: 'dict[str, float]' = <factory>, tags: 'list[str]' = <factory>) -> None", 'fields': ['model', 'seed', 'score', 'metrics', 'tags'], 'slots_has_dict': False, 'slots_extra': 'AttributeError', 'asdict_roundtrip': True, 'shared_class_tags_after_append': ['run-1'], 'shared_class_is_same_list': True}
validation 4 ['model must not be empty', 'seed must be non-negative', 'score must be between 0 and 1', 'metric values must be between 0 and 1']
tracker {'name': 'small benchmark', 'run_count': 9, 'scores': {'linear': [0.72, 0.74, 0.76], 'tree': [0.8, 0.82, 0.84], 'forest': [0.86, 0.88, 0.9]}, 'summary': {'forest': {'n': 3, 'mean': 0.88, 'stdev': 0.02}, 'linear': {'n': 3, 'mean': 0.74, 'stdev': 0.02}, 'tree': {'n': 3, 'mean': 0.82, 'stdev': 0.02}}, 'best': {'model': 'forest', 'seed': 2, 'score': 0.9}, 'filter_threshold': 0.85, 'filter_085': 3, 'filter_models': ['forest'], 'roundtrip_equal': True, 'json_chars': 927, 'restored_run_count': 9}
```
exit code: 0

