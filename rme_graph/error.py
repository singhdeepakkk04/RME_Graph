class RmeError(Exception):
    """Base class for all RME exceptions."""
    pass

class DatabaseError(RmeError):
    """Raised when a database operation fails."""
    pass

class NotInitializedError(RmeError):
    """Raised when attempting to run commands before `rme init`."""
    def __init__(self):
        super().__init__("No .rme/ directory found. Run `rme init` first.")

class NotIndexedError(RmeError):
    """Raised when attempting to run queries before `rme index`."""
    def __init__(self):
        super().__init__("No memory.db found. Run `rme index` first.")

class UnsupportedLanguageError(RmeError):
    """Raised when encountering an unsupported programming language."""
    def __init__(self, language: str):
        super().__init__(f"Unsupported language: {language}")
