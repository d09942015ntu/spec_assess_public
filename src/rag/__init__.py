__all__ = ["RAGRetriever"]


def __getattr__(name: str):
    if name == "RAGRetriever":
        from .retriever import RAGRetriever

        return RAGRetriever
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
