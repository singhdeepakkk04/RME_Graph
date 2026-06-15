import re
from typing import List, Tuple

class DBExtractor:
    """Heuristic regex-based extractor for Database CRUD operations."""

    # --- Existing SQL patterns (unchanged) ---
    SQL_SELECT = re.compile(r'(?i)\bSELECT\b.*?\bFROM\b\s+([a-zA-Z0-9_]+)')
    SQL_INSERT = re.compile(r'(?i)\bINSERT\s+INTO\b\s+([a-zA-Z0-9_]+)')
    SQL_UPDATE = re.compile(r'(?i)\bUPDATE\b\s+([a-zA-Z0-9_]+)\s+\bSET\b')
    SQL_DELETE = re.compile(r'(?i)\bDELETE\s+FROM\b\s+([a-zA-Z0-9_]+)')

    # --- Existing ORM patterns (unchanged) ---
    # Django: User.objects.create(...), User.objects.filter(...)
    DJANGO_ORM = re.compile(r'([A-Z][a-zA-Z0-9_]+)\.objects\.(get|filter|all|create|update|delete)')
    # SQLAlchemy classic: db.query(User)
    SQLALCHEMY_READ = re.compile(r'db\.query\(\s*([A-Z][a-zA-Z0-9_]+)\s*\)')

    # --- New: SQLAlchemy session patterns ---
    # session.query(User), session.query(User).filter(...)
    SQLALCHEMY_SESSION_QUERY = re.compile(r'session\.query\(\s*([A-Z][a-zA-Z0-9_]+)\s*\)')
    # SQLAlchemy 2.0: select(User), select(User.id)
    SQLALCHEMY_SELECT2 = re.compile(r'\bselect\s*\(\s*([A-Z][a-zA-Z0-9_]+)\s*[\),]')
    # session.execute(select(User)) — covers the 2.0 execute path
    SQLALCHEMY_EXECUTE = re.compile(r'session\.execute\s*\(.*?([A-Z][a-zA-Z0-9_]+).*?\)')
    # SQLAlchemy declarative: User.query.filter_by(...), User.query.all()
    SQLALCHEMY_DECLARATIVE = re.compile(
        r'([A-Z][a-zA-Z0-9_]+)\.query\.(filter|filter_by|get|get_or_404|all|first|count|one)'
    )
    # session.add(user_obj), session.delete(user_obj) — write ops on instance vars
    # We match the model name from common assignment patterns like `user = User(...)`
    SQLALCHEMY_SESSION_ADD = re.compile(r'session\.(add|merge)\s*\(\s*(\w+)\s*\)')
    SQLALCHEMY_SESSION_DELETE = re.compile(r'session\.delete\s*\(\s*(\w+)\s*\)')

    # --- New: Tortoise ORM (async) ---
    # await User.filter(...).all(), await User.get(id=1), await User.create(...)
    TORTOISE_ORM = re.compile(
        r'await\s+([A-Z][a-zA-Z0-9_]+)\.(filter|exclude|get|get_or_none|all|create|update|delete|bulk_create)'
    )
    # await User.filter(...).update(...) — chained update
    TORTOISE_CHAIN = re.compile(r'await\s+([A-Z][a-zA-Z0-9_]+)\.filter.*?\.(update|delete)\s*\(')

    # --- New: Peewee ORM ---
    # User.select(), User.get(), User.create(...), User.delete().where(...)
    PEEWEE_ORM = re.compile(
        r'([A-Z][a-zA-Z0-9_]+)\.(select|get|get_by_id|get_or_none|create|delete_by_id|insert|update)\s*\('
    )
    # Model.delete().where(...).execute() — Peewee bulk delete
    PEEWEE_DELETE_WHERE = re.compile(r'([A-Z][a-zA-Z0-9_]+)\.delete\(\)\.where\(')

    # --- New: SQLModel (FastAPI style) ---
    # session.exec(select(User)), db.exec(select(User))
    SQLMODEL_EXEC = re.compile(r'(?:session|db)\.exec\s*\(\s*select\s*\(\s*([A-Z][a-zA-Z0-9_]+)\s*\)')
    # session.add(hero), session.get(User, user_id)
    SQLMODEL_GET = re.compile(r'(?:session|db)\.get\s*\(\s*([A-Z][a-zA-Z0-9_]+)\s*,')

    @classmethod
    def extract_crud(cls, source_code: str) -> List[Tuple[str, str]]:
        """Parse source code and return (table_name, operation_type) tuples.

        operation_type is one of: db_read, db_write, db_update, db_delete
        """
        results = set()

        # --- Existing SQL patterns ---
        for match in cls.SQL_SELECT.finditer(source_code):
            results.add((match.group(1).lower(), 'db_read'))
        for match in cls.SQL_INSERT.finditer(source_code):
            results.add((match.group(1).lower(), 'db_write'))
        for match in cls.SQL_UPDATE.finditer(source_code):
            results.add((match.group(1).lower(), 'db_update'))
        for match in cls.SQL_DELETE.finditer(source_code):
            results.add((match.group(1).lower(), 'db_delete'))

        # --- Existing ORM patterns ---
        for match in cls.DJANGO_ORM.finditer(source_code):
            model_name = match.group(1).lower()
            method = match.group(2).lower()
            if method in ('get', 'filter', 'all'):
                results.add((model_name, 'db_read'))
            elif method == 'create':
                results.add((model_name, 'db_write'))
            elif method == 'update':
                results.add((model_name, 'db_update'))
            elif method == 'delete':
                results.add((model_name, 'db_delete'))

        for match in cls.SQLALCHEMY_READ.finditer(source_code):
            results.add((match.group(1).lower(), 'db_read'))

        # --- New: SQLAlchemy session ---
        for match in cls.SQLALCHEMY_SESSION_QUERY.finditer(source_code):
            results.add((match.group(1).lower(), 'db_read'))

        for match in cls.SQLALCHEMY_SELECT2.finditer(source_code):
            results.add((match.group(1).lower(), 'db_read'))

        for match in cls.SQLALCHEMY_DECLARATIVE.finditer(source_code):
            model_name = match.group(1).lower()
            method = match.group(2).lower()
            if method in ('filter', 'filter_by', 'get', 'get_or_404', 'all', 'first', 'count', 'one'):
                results.add((model_name, 'db_read'))

        # session.add / session.merge → write
        for match in cls.SQLALCHEMY_SESSION_ADD.finditer(source_code):
            # The variable name (group 2) isn't the model name — skip to avoid noise
            pass

        # --- New: Tortoise ORM ---
        for match in cls.TORTOISE_ORM.finditer(source_code):
            model_name = match.group(1).lower()
            method = match.group(2).lower()
            if method in ('filter', 'exclude', 'get', 'get_or_none', 'all'):
                results.add((model_name, 'db_read'))
            elif method in ('create', 'bulk_create'):
                results.add((model_name, 'db_write'))
            elif method == 'update':
                results.add((model_name, 'db_update'))
            elif method == 'delete':
                results.add((model_name, 'db_delete'))

        for match in cls.TORTOISE_CHAIN.finditer(source_code):
            model_name = match.group(1).lower()
            method = match.group(2).lower()
            if method == 'update':
                results.add((model_name, 'db_update'))
            elif method == 'delete':
                results.add((model_name, 'db_delete'))

        # --- New: Peewee ORM ---
        for match in cls.PEEWEE_ORM.finditer(source_code):
            model_name = match.group(1).lower()
            method = match.group(2).lower()
            if method in ('select', 'get', 'get_by_id', 'get_or_none'):
                results.add((model_name, 'db_read'))
            elif method in ('create', 'insert'):
                results.add((model_name, 'db_write'))
            elif method == 'update':
                results.add((model_name, 'db_update'))
            elif method in ('delete', 'delete_by_id'):
                results.add((model_name, 'db_delete'))

        for match in cls.PEEWEE_DELETE_WHERE.finditer(source_code):
            results.add((match.group(1).lower(), 'db_delete'))

        # --- New: SQLModel ---
        for match in cls.SQLMODEL_EXEC.finditer(source_code):
            results.add((match.group(1).lower(), 'db_read'))

        for match in cls.SQLMODEL_GET.finditer(source_code):
            results.add((match.group(1).lower(), 'db_read'))

        return list(results)
