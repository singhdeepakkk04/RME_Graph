def login_user(username):
    # This should trigger a db_read on "user" from SQLAlchemy regex
    user = db.query(User).filter(name=username)
    # This should trigger a db_read on "sessions" from SQL SELECT regex
    cursor.execute("SELECT * FROM sessions WHERE username = 'admin'")
    return user

def create_user():
    # This should trigger a db_write on "users" from SQL INSERT regex
    cursor.execute("INSERT INTO users (name) VALUES ('admin')")
    
def update_profile():
    # This should trigger a db_update on "profile" from Django ORM regex
    Profile.objects.update(status='active')
