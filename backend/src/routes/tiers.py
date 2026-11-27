from fastapi import APIRouter
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.schemas.tiers import (
    ApplicationCreate,
    ApplicationInfo,
    PreviewCreate,
    UnveilCreate,
)
from src.services import tiers
from src.utils.csv_files import write_rows

router = APIRouter(prefix="/tiers")


@router.get("/state")
def state(session: Db, actor: Actor):
    return {"weight": tiers.current_weight(session), "field": "smoothing"}


@router.post("/preview")
def preview(payload: PreviewCreate, session: Db, actor: Writer):
    return tiers.preview(session, payload.dataset_id, payload.candidates, payload.incumbent)


@router.get("/applications")
def list_all(session: Db, actor: Actor):
    return tiers.list_applications(session, actor)


@router.post("/applications", response_model=ApplicationInfo, status_code=201)
def create(payload: ApplicationCreate, session: Db, actor: Writer):
    return tiers.create_application(session, payload, actor)


@router.get("/applications/{application_id}", response_model=ApplicationInfo)
def detail(application_id: int, session: Db, actor: Actor):
    application, batches = tiers.get_application(session, application_id, actor)
    return tiers.application_info(application, batches, include_result=True)


@router.post("/applications/{application_id}/batches/{batch_id}/unveil", response_model=ApplicationInfo)
def unveil(application_id: int, batch_id: str, payload: UnveilCreate, session: Db, actor: Admin):
    return tiers.unveil(session, application_id, batch_id, payload.labels, actor)


@router.post("/applications/{application_id}/withdraw", response_model=ApplicationInfo)
def withdraw(application_id: int, session: Db, actor: Admin):
    return tiers.withdraw(session, application_id, actor)


@router.get("/applications/{application_id}/export/{key}")
def export(application_id: int, key: str, session: Db, actor: Actor):
    table = tiers.export_table(session, application_id, key, actor)
    return Response(write_rows(table["columns"], table["rows"]), media_type="text/csv",
                    headers={"Content-Disposition":
                             f'attachment; filename="tier-{application_id}-{table["key"]}.csv"'})
