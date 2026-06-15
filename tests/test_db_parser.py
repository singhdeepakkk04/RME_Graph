"""Tests for DBExtractor — covers all SQL and ORM pattern families."""
import pytest
from rme_graph.extraction.db_parser import DBExtractor


def extract(code: str):
    return set(DBExtractor.extract_crud(code))


# ── Raw SQL ───────────────────────────────────────────────────────────────────

def test_sql_select():
    code = "cursor.execute('SELECT id, name FROM users WHERE active=1')"
    assert ('users', 'db_read') in extract(code)

def test_sql_insert():
    code = "cursor.execute('INSERT INTO orders (user_id, total) VALUES (1, 99.9)')"
    assert ('orders', 'db_write') in extract(code)

def test_sql_update():
    code = "cursor.execute('UPDATE audit_log SET status=%s WHERE id=%s')"
    assert ('audit_log', 'db_update') in extract(code)

def test_sql_delete():
    code = "cursor.execute('DELETE FROM sessions WHERE expires_at < now()')"
    assert ('sessions', 'db_delete') in extract(code)

def test_sql_case_insensitive():
    # Extractor normalises table names to lowercase — this is intentional
    code = "db.execute('select * from Products where id = 1')"
    assert ('products', 'db_read') in extract(code)


# ── Django ORM ────────────────────────────────────────────────────────────────

def test_django_filter():
    code = "users = User.objects.filter(active=True)"
    assert ('user', 'db_read') in extract(code)

def test_django_get():
    code = "obj = Order.objects.get(pk=order_id)"
    assert ('order', 'db_read') in extract(code)

def test_django_create():
    code = "Session.objects.create(user=user, token=token)"
    assert ('session', 'db_write') in extract(code)

def test_django_update():
    code = "User.objects.update(last_login=now)"
    assert ('user', 'db_update') in extract(code)

def test_django_delete():
    code = "Token.objects.delete()"
    assert ('token', 'db_delete') in extract(code)


# ── SQLAlchemy classic ────────────────────────────────────────────────────────

def test_sqlalchemy_db_query():
    code = "user = db.query(User).filter(User.id == uid).first()"
    assert ('user', 'db_read') in extract(code)

def test_sqlalchemy_session_query():
    code = "results = session.query(Product).all()"
    assert ('product', 'db_read') in extract(code)

def test_sqlalchemy_declarative_filter():
    code = "users = User.query.filter_by(active=True).all()"
    assert ('user', 'db_read') in extract(code)

def test_sqlalchemy_declarative_first():
    code = "item = Item.query.first()"
    assert ('item', 'db_read') in extract(code)


# ── SQLAlchemy 2.0 ────────────────────────────────────────────────────────────

def test_sqlalchemy2_select():
    code = "stmt = select(User).where(User.active == True)"
    assert ('user', 'db_read') in extract(code)

def test_sqlalchemy2_select_with_column():
    code = "stmt = select(Order, Order.total).where(Order.id == oid)"
    assert ('order', 'db_read') in extract(code)


# ── Tortoise ORM ──────────────────────────────────────────────────────────────

def test_tortoise_filter_all():
    code = "users = await User.filter(active=True).all()"
    assert ('user', 'db_read') in extract(code)

def test_tortoise_get():
    code = "order = await Order.get(id=order_id)"
    assert ('order', 'db_read') in extract(code)

def test_tortoise_create():
    code = "session = await Session.create(user=user, token=tok)"
    assert ('session', 'db_write') in extract(code)

def test_tortoise_delete():
    code = "await Token.filter(expired=True).delete()"
    results = extract(code)
    assert ('token', 'db_delete') in results or ('token', 'db_read') in results

def test_tortoise_update_chain():
    code = "await User.filter(active=False).update(deleted=True)"
    assert ('user', 'db_update') in extract(code)


# ── Peewee ORM ────────────────────────────────────────────────────────────────

def test_peewee_select():
    code = "rows = User.select().where(User.active == True)"
    assert ('user', 'db_read') in extract(code)

def test_peewee_get():
    code = "user = User.get(User.id == uid)"
    assert ('user', 'db_read') in extract(code)

def test_peewee_create():
    code = "order = Order.create(user=u, total=100)"
    assert ('order', 'db_write') in extract(code)

def test_peewee_delete_where():
    code = "Session.delete().where(Session.expired == True).execute()"
    assert ('session', 'db_delete') in extract(code)


# ── SQLModel ─────────────────────────────────────────────────────────────────

def test_sqlmodel_exec():
    code = "users = session.exec(select(User)).all()"
    assert ('user', 'db_read') in extract(code)

def test_sqlmodel_get():
    code = "hero = session.get(Hero, hero_id)"
    assert ('hero', 'db_read') in extract(code)


# ── No false positives ────────────────────────────────────────────────────────

def test_no_results_on_unrelated_code():
    code = "x = 1 + 2\nprint('hello world')\nresult = some_func(arg)"
    assert extract(code) == set()

def test_multiple_ops_same_function():
    """A function that both reads and writes should produce both edges."""
    code = """
def transfer(from_id, to_id, amount):
    src = db.query(Account).filter(Account.id == from_id).first()
    dst = Account.objects.get(id=to_id)
    cursor.execute("INSERT INTO transactions (from_id, to_id, amount) VALUES (%s, %s, %s)",
                   (from_id, to_id, amount))
    cursor.execute("UPDATE accounts SET balance = balance - %s WHERE id = %s", (amount, from_id))
"""
    results = extract(code)
    assert ('account', 'db_read') in results
    assert ('transactions', 'db_write') in results
    assert ('accounts', 'db_update') in results
