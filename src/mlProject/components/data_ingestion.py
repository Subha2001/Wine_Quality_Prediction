import os
import urllib.request as request
import zipfile
from mlProject import logger
from mlProject.utils.common import get_size
from mlProject.entity.config_entity import DataIngestionConfig
from pathlib import Path



class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    # Downloads file from source URL to local data file path
    def download_file(self):
        if not os.path.exists(self.config.local_data_file):
            # Create directory if it does not exist
            filename, headers = request.urlretrieve(
                url = self.config.source_URL,
                filename = self.config.local_data_file
            )
            logger.info(f"{filename} download! with following info: \n{headers}")
        else:
            logger.info(f"File already exists of size: {get_size(Path(self.config.local_data_file))}")


    # Extracts the zip file into the data directory
    def extract_zip_file(self):
        """
        zip_file_path: str
        Extracts the zip file into the data directory
        Function returns None

        Purpose: To extract the zip file into the data directory
        """
        unzip_path = self.config.unzip_dir
        os.makedirs(unzip_path, exist_ok=True)
        with zipfile.ZipFile(self.config.local_data_file, 'r') as zip_ref:
            zip_ref.extractall(unzip_path)

        # Fail loudly if no CSV was produced — a renamed file in the zip would otherwise
        # propagate silently and break stage 2 schema validation.
        extracted_csvs = list(Path(unzip_path).glob("*.csv"))
        if not extracted_csvs:
            raise FileNotFoundError(
                f"No CSV files found in '{unzip_path}' after extraction. "
                "The zip archive may contain a differently named file — check the source URL."
            )
        logger.info(f"Extraction produced {len(extracted_csvs)} CSV file(s): {[f.name for f in extracted_csvs]}")
  