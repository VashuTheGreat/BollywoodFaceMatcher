import fastapi
from fastapi import Request, UploadFile, BackgroundTasks
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from src.BollyWoodFaceMatcher.pipelines.run_pipeline import RunPipeline
from src.BollyWoodFaceMatcher.entity.config_entity import FaceMatcherConfig
import os
import time

router = fastapi.APIRouter()
templates = Jinja2Templates(directory="api/templates")

def delete_file(file_path: str):
    time.sleep(10)
    if os.path.exists(file_path):
        os.remove(file_path)

@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@router.post("/get_similar_face")
async def get_similar_face(image: UploadFile, background_tasks: BackgroundTasks):
    try:
        os.makedirs("artifacts/images", exist_ok=True)
        
        file_path = f"artifacts/images/{image.filename}"
        with open(file_path, "wb") as f:
            f.write(await image.read())
            
        background_tasks.add_task(delete_file, file_path)
        
        face_config = FaceMatcherConfig()
        pipeline = RunPipeline(config_entity=face_config)
        
        result_list = await pipeline.initiate_pipeline(image_path=file_path)
        
        return result_list
        
    except Exception as e:
        return {"error": str(e)}
