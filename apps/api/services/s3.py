import boto3
import logging
import tempfile
from botocore.exceptions import ClientError
from pathlib import Path


from config import settings

logger = logging.getLogger(__name__)


class S3Service:
    """Service for downloading files from S3."""

    def __init__(self):
        """Initialize S3 service for downloads only."""
        try:
            settings.validate_s3_config()
            self.s3_client = boto3.client(
                "s3",
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                region_name=settings.AWS_REGION,
            )
            self.bucket_name = settings.S3_BUCKET_NAME
            logger.info(f"S3 service initialized for bucket: {self.bucket_name}")
        except Exception as e:
            logger.error(f"Failed to initialize S3 service: {e}")
            raise

    def download_file(self, s3_key: str) -> Path:
        """
        Download a file from S3 to temporary storage.

        Args:
            s3_key: S3 key of the file

        Returns:
            Path to the downloaded temporary file
        """
        try:
            # Create temporary file
            temp_dir = Path(tempfile.mkdtemp())
            filename = s3_key.split("/")[-1]
            local_path = temp_dir / filename

            # Download from S3
            self.s3_client.download_file(self.bucket_name, s3_key, str(local_path))
            logger.info(f"Successfully downloaded {s3_key} from S3 to {local_path}")
            return local_path

        except Exception as e:
            logger.error(f"Failed to download {s3_key} from S3: {e}")
            raise

    def file_exists(self, s3_key: str) -> bool:
        """
        Check if a file exists in S3.

        Args:
            s3_key: S3 key to check

        Returns:
            True if file exists, False otherwise
        """
        try:
            self.s3_client.head_object(Bucket=self.bucket_name, Key=s3_key)
            return True
        except ClientError:
            return False
