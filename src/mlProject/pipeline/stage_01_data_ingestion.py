from mlProject.config.configuration import ConfigurationManager
from mlProject.components.data_ingestion import DataIngestion
from mlProject import logger



STAGE_NAME = "Data Ingestion stage"

class DataIngestionTrainingPipeline:
    def __init__(self):
        pass
    
    # Main function to start data ingestion (download and extract)
    def main(self):
        config = ConfigurationManager() # Initialize configuration manager from configuration module (configuration.py)
        data_ingestion_config = config.get_data_ingestion_config() # Get data ingestion configuration
        data_ingestion = DataIngestion(config=data_ingestion_config) # Initialize data ingestion component from data_ingestion module (data_ingestion.py)
        data_ingestion.download_file() # Download the data file
        data_ingestion.extract_zip_file() # Extract the downloaded zip file

