"""
Script to start the FastAPI server with uvicorn.

This script launches the API server with the following configuration:
- Host: 0.0.0.0 (accessible from any network interface)
- Port: 8000
- Auto-reload: Enabled (for development convenience)
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
