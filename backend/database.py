"""SQLite database setup and upload metadata tracking via SQLAlchemy."""

from datetime import datetime
from sqlalchemy import create_engine, Column, String, Integer, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./data/uploads.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class UploadRecord(Base):
    """ORM model representing a single PDF upload event."""

    __tablename__ = "uploads"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    doc_id = Column(String, unique=True, nullable=False)
    uploaded_at = Column(DateTime, default=datetime.utcnow)


def init_db() -> None:
    """
    Create all database tables if they do not already exist.
    Called once on FastAPI startup.
    """
    Base.metadata.create_all(bind=engine)


def save_upload_record(filename: str, doc_id: str) -> None:
    """
    Insert a new upload record into the SQLite database.

    Args:
        filename: The original filename of the uploaded PDF.
        doc_id: The UUID assigned to this document.
    """
    db = SessionLocal()
    try:
        record = UploadRecord(filename=filename, doc_id=doc_id)
        db.add(record)
        db.commit()
    finally:
        db.close()


def list_uploads() -> list[dict]:
    """
    Retrieve all upload records from the database.

    Returns:
        A list of dicts with keys: id, filename, doc_id, uploaded_at.
    """
    db = SessionLocal()
    try:
        records = db.query(UploadRecord).order_by(UploadRecord.uploaded_at.desc()).all()
        return [
            {
                "id": r.id,
                "filename": r.filename,
                "doc_id": r.doc_id,
                "uploaded_at": str(r.uploaded_at),
            }
            for r in records
        ]
    finally:
        db.close()
