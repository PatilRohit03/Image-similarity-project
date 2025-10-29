# Image Similarity Checker

This project is a full-stack web application that allows users to upload two images and compute their similarity using both deep learning (Semantic) and traditional image processing (Structural).

## Project Structure

-   `/backend`: FastAPI server (Python)
-   `/frontend`: React application (JavaScript)

## How to Run the Application

You will need two terminals running at the same time.

### 1. Run the Back-End (Python)

1.  Navigate to the backend directory:
    `cd backend`

2.  (Recommended) Create and activate a virtual environment:
    `python -m venv venv`
    `.\venv\Scripts\activate`

3.  Install the required packages:
    `pip install -r requirements.txt`

4.  Run the FastAPI server:
    `uvicorn main:app --reload`

The API server will be running at `http://localhost:8000`.

### 2. Run the Front-End (React)

1.  Open a **new terminal**.
2.  Navigate to the frontend directory:
    `cd frontend`

3.  Install the required node modules (only need to do this once):
    `npm install`

4.  Run the React app:
    `npm start`

Your browser will automatically open to `http://localhost:3000`, where you can use the application.