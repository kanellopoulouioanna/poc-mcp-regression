# PoC MCP Regression Routing Infrastructure

## Data Generation 
If you need to reconstruct or generate the training, validation, and testing datasets from scratch, run the data generation script:
```bash
python data/generate_candidate_csvs.py
```

## Installation
```bash
pip install -r requirements.txt
```

## Start the MCP Server 
```bash
python server/mcp_server.py
```

## Run the Client Pipeline
```bash
python client/mcp_client.py
```