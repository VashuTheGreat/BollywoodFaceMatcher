import fastapi

from api.BollyWoodFaceMatcher.routes import get_similar_face

app=fastapi.FastAPI()

app.include_router(get_similar_face.router)

