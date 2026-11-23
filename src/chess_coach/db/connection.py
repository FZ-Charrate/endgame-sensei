# connection.py
# Opens and returns a connection to the PostgreSQL database.
# Called once at startup by models.py and queries.py.
# We can just open a connection, save whatever we need, and close it at the end
import os
import psycopg2
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))


def get_connection():
    """
    Reads credentials from .env and returns an open psycopg2 connection.

    TODO: read these 5 variables from the environment:
          DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD

    TODO: call psycopg2.connect() with those 5 values and return the result
          psycopg2.connect(host=..., port=..., dbname=..., user=..., password=...)
    """
    host     = os.getenv("DB_HOST")  # TODO
    port     = os.getenv("DB_PORT")  # TODO
    dbname   = os.getenv("DB_NAME")  # TODO
    user     = os.getenv("DB_USER")  # TODO
    password = os.getenv("DB_PASSWORD")  # TODO

    conn = psycopg2.connect(
        host=host,
        database=dbname,
        user=user,
        password=password,
        port=port
    )

    return conn  # TODO