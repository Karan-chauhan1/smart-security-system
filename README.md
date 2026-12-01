# Smart Security System — Web Demo

A browser-based adaptation of the college minor project.

## Run locally
1. Install Python 3.10 or 3.11.
2. Create and activate a virtual environment.
3. Run `pip install -r requirements.txt`.
4. Run `streamlit run app.py`.
5. Open the local URL and allow camera access.

## Deploy online (Streamlit Community Cloud)
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and `.streamlit/config.toml`.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose the repository, branch, and `app.py`.
4. Deploy. Streamlit will provide the public URL.
5. Open the URL over HTTPS and allow webcam access.

## Notes
- First startup downloads the YOLOv8n model and may take a few minutes.
- The app needs a browser camera permission and a working HTTPS deployment.
- This is a demonstration only. "No face detected" can happen because of angle, lighting,
  occlusion or detector limitations; it is not proof of suspicious activity.
- Desktop-only macOS audio playback and terminal input from the original Python program
  are not part of the browser version.
