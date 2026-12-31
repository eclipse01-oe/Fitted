from app.config.storage_service import SupabaseStorage
from app.config.settings import root_path, test_uuid


storage = SupabaseStorage()

METADATA_DIR = root_path / "metadata"

METADATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

metadata = storage.download_upload(
    section="metadata",
    uuid=test_uuid,
    file_format="json",
)

metadata_path = (
    METADATA_DIR
    / f"{test_uuid}.json"
)

metadata_path.write_bytes(
    metadata
)

print(f"Metadata file saved to {metadata_path}")
