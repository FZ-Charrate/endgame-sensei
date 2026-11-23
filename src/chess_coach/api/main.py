# How does FastApi work ?
# First we have THE app : app = FastAPI(), this is the main application, or server, it's a FastAPI() instance
# Second : endpoints, in order to acsess your fastapi interface, u acess it trough http://localhost:port, for endpoints, they are defined like so @app.get("/endpoint_name"), they are like functions of your app, s u acess them like so : http://localhost:port/endpoint_name
#How evrthng works together : browser/client → FastAPI endpoint → pipeline.py / queries.py → response, depends on what we want