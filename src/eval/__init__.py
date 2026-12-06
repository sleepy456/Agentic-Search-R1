"""Stage 2 data preparation and multi-mode baseline evaluation package."""

from .data_prep import (
    build_verl_qa_record,
    convert_raw_qa_list,
    deduplicate_corpus_passages,
    extract_hotpotqa_passages,
    load_dataset_records,
    save_corpus_jsonl,
    save_verl_dataset,
)
from .evaluator import (
    CallableBackend,
    EvalMode,
    EvalSummary,
    GenerationBackend,
    HFTransformersBackend,
    OpenAICompatBackend,
    SampleEvalResult,
    evaluate_dataset,
    run_single_example,
)

__all__ = [
    "CallableBackend",
    "EvalMode",
    "EvalSummary",
    "GenerationBackend",
    "HFTransformersBackend",
    "OpenAICompatBackend",
    "SampleEvalResult",
    "build_verl_qa_record",
    "convert_raw_qa_list",
    "deduplicate_corpus_passages",
    "evaluate_dataset",
    "extract_hotpotqa_passages",
    "load_dataset_records",
    "run_single_example",
    "save_corpus_jsonl",
    "save_verl_dataset",
]
