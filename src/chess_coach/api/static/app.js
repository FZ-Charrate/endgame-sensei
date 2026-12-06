// app.js — Endgame Sensei frontend logic

const API = "http://localhost:8000";

// ── State ──────────────────────────────────────────────────────────
let board     = null;     // chessboard.js instance (renders the board)
let chess     = null;     // chess.js instance (validates moves locally)
let gameId    = null;     // session ID received from /game/start
let userColor = "white";  // chosen by the user before starting, white is default


// ── Color toggle ───────────────────────────────────────────────────
function selectColor(color) {
    userColor = color;
    document.getElementById("btnWhite").classList.toggle("active", color === "white"); // toggle allows you to remove or add classes if condition is True
    document.getElementById("btnBlack").classList.toggle("active", color === "black");
}


// ── Board initialisation ───────────────────────────────────────────
function initBoard(fen, orientation) {
    /*
     TODO:
      1. If board is not null (a previous game exists), call board.destroy()
      2. Create a new chess.js instance: chess = new Chess(fen)
      3. Initialise chessboard.js:
            board = Chessboard("board", {
                position:    fen,
                orientation: orientation,       // "white" or "black"
                draggable:   true,
                onDrop:      onDrop,
                onSnapEnd:   onSnapEnd,
                pieceTheme:  "https://unpkg.com/@chrisoakman/chessboardjs@1.0.0/dist/img/chesspieces/wikipedia/{piece}.png"
            })
    */
   if (board !== null ){
    board.destroy() // This is a Chessboard(...) methode, it's already loaded in the html
   }
   chess = new Chess(fen) //this is a Chess() object (already loaded in <script>)
   board = Chessboard("board", { // "board" is the id oh the html elmnt
                position:    fen,
                orientation: orientation,       // "white" or "black"
                draggable:   true,
                onDrop:      onDrop,
                onSnapEnd:   onSnapEnd,
                pieceTheme: function(piece) {
    return "/static/img/chesspieces/wikipedia/" + piece + ".png";
}
            }) // This is the board, it's just a visual, so it needs two functions : 
            // - onDrop, this one runs right after the user makes the move, it uppdates the actual Chess() object, and makes sure the move is leagal and communicates with the server (here all the logical changes happen)
            // - onSnapEnd : this is a function that runs after the move is done, so it's leagal and the chess object is already uppdated and we communicated with the fastapi server, and now we just uppdate the visuals
        }
function onSnapEnd() {
    // Called after a drag animation finishes — keep board in sync with chess.js
    // TODO: board.position(chess.fen())
    board.position(chess.fen())
}


// ── Start game ─────────────────────────────────────────────────────
async function startGame() { // async to use await
    const policy = document.getElementById("policySelect").value; // random is default because it's the first choice

    /*
     TODO:
      1. POST to `${API}/game/start`
         Body: { "policy": policy, "user_color": userColor }
         Headers: { "Content-Type": "application/json" }
         Use fetch() with method "POST" and JSON.stringify() for the body.

      2. Parse the JSON response → { game_id, fen, agent_color }

      3. Save game_id into the gameId variable

      4. Call initBoard(fen, userColor)

      5. Show #panelGame and hide #panelSetup:
            document.getElementById("panelGame").classList.remove("hidden")
            document.getElementById("panelSetup").classList.add("hidden")

      6. Set #turnDisplay to "Your turn" (user always moves first on their color)

      7. If agent_color === "white", the agent moves first — call makeAgentMove()
         (because white moves first in chess, and the agent is white)
    */

    // POST : give the data as json to the server
    // GET : get the data from the server
    // First step, we'll give the data to the server to execute the start game endpoint
    // We have def start_game(req: StartGameRequest), req has two things :     policy:     str   # "random" | "stockfish" | "rl" and user_color: str 
    const post_results = await fetch(`${API}/game/start`, // This is the URL
          {
          method: "POST",                                    // the HTTP method
          headers: { "Content-Type": "application/json" },   // tells the server "the body is JSON"
          body: JSON.stringify({ policy: policy, user_color: userColor })
        }
    ) // return {"game_id": game_id, "fen": starting_fen, "agent_color": "black" if agent_color == chess.BLACK else "white"}
    const data = await post_results.json();   // parse the server's JSON reply into a JS object
    console.log("Post results :",data.game_id, data.fen, data.agent_color);
    gameId = data.game_id
    initBoard(data.fen,userColor) // initialize the board
    document.getElementById("panelGame").classList.remove("hidden") // these are game info (remove the hidden class so that we show them)
    document.getElementById("panelSetup").classList.add("hidden") // This is shown before the game starts, once it starts we hide them (add the hidden class)

    // If user is white → their turn first
   // If user is black → agent is white → agent moves first → call makeAgentMove()
if (userColor === "black") {
    makeAgentMove(); // This is the first move
} else {
    document.getElementById("turnDisplay").textContent = "Your turn"; // this just shows the txt, "Your turn"
}


}


// ── User drops a piece ─────────────────────────────────────────────
async function onDrop(source, target) {
    /*
     TODO:
      1. Try the move locally with chess.js to catch illegal moves early:
            const move = chess.move({ from: source, to: target, promotion: "q" })
         If move === null, the move is illegal → return "snapback"
         (chessboard.js will animate the piece back)

      2. Send the move to the server:
            POST to `${API}/game/${gameId}/move`
            Body: { "move": source + target }  e.g. "e2e4"
         This is async — use an immediately-invoked async function or .then()

      3. Parse response: { fen, agent_move, is_game_over, result }

      4. If is_game_over is true:
            - Show the result (e.g. alert or update a UI element)
            - Disable dragging: board.draggable = false (or re-init with draggable: false)
            - Return early

      5. If agent_move is not null:
            - Load the returned fen (which already includes agent's move):
                  chess.load(fen)
                  board.position(chess.fen())
            - Display the agent's move in #agentMoveDisplay
            - Append both moves to the move log via appendMoveLog()

      6. Update #turnDisplay

      7. Call updatePattern() to classify the new position
    */

      const move = chess.move({ from: source, to: target, promotion: "q" }) // This always premotes to a queen, we can add premotions later after everything is fully functional
      if (move === null){
        return "snapback" // chess.js will animate the move back
      } 

      // if the move is leagal we'll send the app a MoveRequest @app.post("/game/{game_id}/move") : args : (game_id: str, req: MoveRequest) MoveRequest is {move ; str}, 
      // and returns : return {"fen": board.fen(), "agent_move": str(agent_move), "is_game_over": board.is_game_over(), "result": board.result()}
      const post_results = await fetch(`${API}/game/${gameId}/move`, // This is the URL
          {
          method: "POST",                                    // the HTTP method
          headers: { "Content-Type": "application/json" },   // tells the server "the body is JSON"
          body: JSON.stringify({ move: source + target })
        } );
        const data = await post_results.json();

        if (data.is_game_over) {
                document.getElementById("turnDisplay").textContent = "Game over: " + data.result;
                board.draggable = false;
                return;
        }
        if (data.agent_move !== null) {
            const fen = data.fen;
            chess.load(fen); // uppdate the chess object
            board.position(chess.fen()); // Uppdate visuals
            document.getElementById("agentMoveDisplay").textContent = data.agent_move;
            appendMoveLog(source+target);
            appendMoveLog(data.agent_move);
            document.getElementById("turnDisplay").textContent = "Your turn";
            updatePattern();
            return;

        }
        return;
        
}


// ── Pattern classifier ─────────────────────────────────────────────
async function updatePattern() {
    /*
     TODO:
      1. POST to `${API}/classify`
         Body: { "fen": chess.fen() }

      2. Parse { pattern }

      3. Set #patternDisplay textContent to pattern
    */
   // classify : args : req: FENRequest (FENRequest is {fen : str} )
   // Returns : {"pattern": pattern}

    const post_results = await fetch(`${API}/classify`, // This is the URL
          {
          method: "POST",                                    // the HTTP method
          headers: { "Content-Type": "application/json" },   // tells the server "the body is JSON"
          body: JSON.stringify({ fen: chess.fen()})
        } );
        const data = await post_results.json();
        const pattern = data.pattern;
        document.getElementById("patternDisplay").textContent = pattern;
}


// ── Coach ──────────────────────────────────────────────────────────
async function askCoach() {
    const query = document.getElementById("queryInput").value.trim();
    if (!query) return;

    // Use current position if a game is running, otherwise use starting FEN
    const fen = chess
        ? chess.fen()
        : "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"; // Syntax : condition ? valueIfTrue : valueIfFalse

    /*
     TODO:
      1. POST to `${API}/explain`
         Body: { "fen": fen, "query": query }

      2. Parse { explanation }

      3. Show #responseBox: document.getElementById("responseBox").classList.remove("hidden")

      4. Set #responseText textContent to explanation
    */

      // explain : args : req: ExplainRequest, ExplainRequest is {fen:   str, query: str}
      // returns : {"explanation": explanation}

      const post_results = await fetch(`${API}/explain`, // This is the URL
          {
          method: "POST",                                    // the HTTP method
          headers: { "Content-Type": "application/json" },   // tells the server "the body is JSON"
          body: JSON.stringify({fen: fen, query:query })
        } );
        const data = await post_results.json();
        const explanation = data.explanation;
        document.getElementById("responseBox").classList.remove("hidden"); // Show the responce box
        document.getElementById("responseText").textContent=explanation;

}


// ── Move log ───────────────────────────────────────────────────────
function appendMoveLog(moveStr) {
    const log = document.getElementById("moveLog");
    // Clear the placeholder on first move
    if (log.querySelector(".move-log-empty")) log.innerHTML = "";
    log.textContent += (log.textContent ? "  " : "") + moveStr;
}


// ── Reset ──────────────────────────────────────────────────────────
function resetGame() {
    gameId = null;
    chess  = null;
    if (board) board.destroy();
    board  = null;

    document.getElementById("panelSetup").classList.remove("hidden");
    document.getElementById("panelGame").classList.add("hidden");
    document.getElementById("moveLog").innerHTML =
        '<span class="move-log-empty">Game moves will appear here</span>';
    document.getElementById("responseBox").classList.add("hidden");
    document.getElementById("agentMoveDisplay").textContent = "—";
    document.getElementById("patternDisplay").textContent   = "—";
    document.getElementById("turnDisplay").textContent      = "—";
}