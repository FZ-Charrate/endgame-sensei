# This file is runned once at the beginning, just to create tables

# models.py
# Runs ONCE to create the games table in PostgreSQL.
# After running it, the table exists permanently — don't run it again.
# If a table exists it doesn't recreate it or touch it (CREATE TABLE IF NOT EXISTS), so save to run multiple times, when we add new tables for example

from chess_coach.db.connection import get_connection


def create_tables():
    """
    Creates the games table if it doesn't already exist.

    The SQL to run:

        CREATE TABLE IF NOT EXISTS games (
            id          SERIAL PRIMARY KEY,
            game_number INTEGER NOT NULL,
            policy      TEXT    NOT NULL,
            fen         TEXT    NOT NULL,
            moves       TEXT    NOT NULL,
            result      TEXT    NOT NULL,
            agent_color TEXT    NOT NULL,
            pattern     TEXT,
            played_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

    TODO: get a connection using get_connection()
    TODO: open a cursor with conn.cursor()
    TODO: execute the SQL above with cursor.execute(...)
    TODO: commit with conn.commit()
    TODO: close the connection with conn.close()
    TODO: print "Tables created." so you know it worked
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""CREATE TABLE IF NOT EXISTS games (
                id          SERIAL PRIMARY KEY,
                game_number INTEGER NOT NULL,
                policy      TEXT    NOT NULL,
                fen         TEXT    NOT NULL,
                moves       TEXT    NOT NULL,
                result      TEXT    NOT NULL,
                agent_color TEXT    NOT NULL,
                pattern     TEXT,
                played_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );""")

    cursor.execute("""CREATE TABLE IF NOT EXISTS eval_results (
                    id          SERIAL PRIMARY KEY,
                    games_before_eval INTEGER NOT NULL,
                    policy      TEXT    NOT NULL,
                    wins         INTEGER,
                    draws       INTEGER,
                    losses       INTEGER,
                    evaluated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    hyperparams TEXT
                );""")


    conn.commit() #This saves changes, u need to commit after each execution that changes smthng (rg: creating a table) but for example for SELECT, we don't need to commit, no changes were made

    conn.close()
    print("Tables created !")


if __name__ == "__main__":
    create_tables()