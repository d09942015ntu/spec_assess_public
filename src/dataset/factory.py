from .base import Dataset, golden_file_path
from .realbench import RealBenchDataset
from .rtllm import RTLLMDataset
from .verilogeval import VerilogEvalDataset


class DatasetFactory:
    """
    Factory that maps a dataset name to its Dataset implementation.

    To add a new dataset:
        1. Create src/dataset/<your_dataset>.py with a class that inherits
           from Dataset, sets ``_FOLDER``, and implements load().
        2. Import it here and add it to _registry.
        3. ``data_folder(name)`` resolves golden paths; keep ``_FOLDER`` as
           the only source of truth for on-disk folder names.
    """

    _registry: dict[str, type[Dataset]] = {
        "verilogeval": VerilogEvalDataset,
        "rtllm": RTLLMDataset,
        "realbench": RealBenchDataset,
    }

    @classmethod
    def from_name(cls, name: str, data_dir: str) -> Dataset:
        key = name.lower()
        if key not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(
                f"Unknown dataset: {name!r}. "
                f"Available datasets: {available}"
            )
        return cls._registry[key](data_dir)

    @classmethod
    def data_folder(cls, name: str) -> str:
        """Return ``Dataset`` subclass ``_FOLDER`` for ``data/<folder>/``."""
        key = name.lower()
        if key not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(
                f"Unknown dataset: {name!r}. "
                f"Available datasets: {available}"
            )
        folder = cls._registry[key]._FOLDER
        if not folder:
            raise ValueError(
                f"Dataset class {cls._registry[key].__name__} has empty _FOLDER"
            )
        return folder

    @classmethod
    def golden_path(cls, name: str, data_dir: str, filename: str) -> str:
        """Path of ``golden_rtl.json`` / ``golden_spec.json`` for a named dataset."""
        return golden_file_path(data_dir, cls.data_folder(name), filename)

    @classmethod
    def register(cls, name: str, dataset_cls: type[Dataset]) -> None:
        cls._registry[name.lower()] = dataset_cls
