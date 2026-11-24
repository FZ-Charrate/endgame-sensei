# This is a helper file, we'll be storing SQL queries here, and while training we'll call them to save games, later we can add other queries to add other things or inspect other stuff

# queries.py
# Functions to insert and read games from the database.
# Called by the training loop to log each game.

from chess_coach.db.connection import get_connection
import json 


def insert_game(conn, game_number: int, policy: str, fen: str,
                moves: str, result: str, agent_color: str, pattern: str):
    """
    Inserts one game row into the games table.

    `conn` is an already-open connection (opened once in the training loop).
    `moves` is a space-separated string of all moves played e.g. "e2e4 e7e5 ..."

    TODO: open a cursor with conn.cursor()
    TODO: execute an INSERT INTO games (...) VALUES (%s, %s, ...) 
          with all 7 values (game_number, policy, fen, moves, result, agent_color, pattern)
    TODO: commit
    """
    cursor = conn.cursor()
    #How to use cur.execute: cur.execute(query,values), query should be pure SQL, so if u need python variables u need to leave placeholders in query that are going to be filled in values.

    query = "INSERT INTO games (game_number, policy, fen, moves, result, agent_color, pattern) VALUES (%s, %s, %s, %s, %s, %s, %s)"
    values = (game_number, policy, fen, moves, result, agent_color, pattern)
    cursor.execute(query, values)
    conn.commit()



def get_games_by_policy(policy: str) -> list:
    """
    Returns all games played by a given policy as a list of tuples.

    TODO: get a connection using get_connection()
    TODO: open a cursor
    TODO: execute SELECT * FROM games WHERE policy = %s  with (policy,)
    TODO: fetch all results with cursor.fetchall()
    TODO: close the connection and return the results
    """
    conn = get_connection()
    cur = conn.cursor()
    cur_query = "SELECT * FROM games WHERE policy = %s"
    cur_value = (policy,) #(policy,) is a tuple while (policy) is like policy, the () don't do anything, that's why we add a ,
    cur.execute(cur_query,cur_value)
    results = cur.fetchall() #return a list of tuples 
    conn.close()
    return results


#This function is needed in the training loop to determin the game number to add to it, since we'll be traning our agents many times we need to keeo track
def get_last_game_number(policy: str) -> int:
    conn = get_connection()
    cur = conn.cursor()

    # TODO: SELECT MAX(game_number) FROM games WHERE policy = %s
    #       use (policy,) as the value tuple

    cur.execute("SELECT MAX(game_number) FROM games WHERE policy = %s", (policy,))

    result = cur.fetchone()
    conn.close()

    # TODO: return result[0] if result[0] is not None, else return 0
    #       (MAX returns None when the table is empty)

    if result[0] is not None :
        return result[0]
    return 0 #empty table








def insert_eval(conn, policy: str, games_before_eval: int,
                wins: int, draws: int, losses: int, hyperparams: dict):
    cursor = conn.cursor()

    # TODO: serialize hyperparams dict to a JSON string with json.dumps()
    hyperparams_str = json.dumps(hyperparams)  # TODO

    # TODO: INSERT INTO eval_results (policy, games_before_eval, wins, draws, losses, hyperparams)
    #       VALUES (%s, %s, %s, %s, %s, %s)
    query  = """INSERT INTO eval_results (policy, games_before_eval, wins, draws, losses, hyperparams)
    VALUES (%s, %s, %s, %s, %s, %s)"""  # TODO
    values = (policy, games_before_eval,wins,draws, losses, hyperparams_str)  # TODO (6 values, hyperparams_str last)
    cursor.execute(query, values)
    conn.commit()


if __name__ == "__main__":
    # Quick test — insert one fake game and read it back
    conn = get_connection()
    insert_game(conn, 1, "random", "rnbqkbnr/...", "e2e4 e7e5", "win", "white", "lucena")
    conn.close()

    games = get_games_by_policy("random")
    print(f"Found {len(games)} games for policy 'random'")
    print(games[0])


    # remove all rows from that table (so we have a copletly new table)
    conn2 = get_connection()
    cur = conn2.cursor()
    cur.execute("TRUNCATE TABLE games")
    conn2.commit()
    conn2.close()
    print("Test game deleted.")

    #Make sure it's deleted
    conn3 = get_connection()
    cur3 = conn3.cursor()
    cur3.execute("SELECT * FROM games")
    games_after_delet = cur3.fetchall()
    print(f"Games After delet :  {len(games_after_delet)}") #0
    conn3.close()
    
    