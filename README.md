# Telegram Bot Moderation API

A lightweight, free-tier optimized FastAPI service for moderating dating profile pictures. It detects faces and filters NSFW content using strict memory constraints.

## Deployment Instructions

### Step 1: Upload to GitHub
1. Create a free GitHub account if you don't have one.
2. Create a new Private Repository.
3. Upload all these files (`main.py`, `requirements.txt`, `render.yaml`, `.gitignore`) into the repository.

### Step 2: Deploy on Render
1. Go to [Render.com](https://render.com/) and sign in with GitHub.
2. Click **New** -> **Blueprint**.
3. Connect your new GitHub repository.
4. Render will automatically read the `render.yaml` file and set up your Free Web Service.

### Step 3: Getting Your API Key
1. Once deployed, go to your Render Dashboard and click on the `telegram-moderation-api` web service.
2. Go to the **Environment** tab.
3. Render automatically generated a secure key for `MODERATION_API_KEY`. Click the eye icon to view and copy it.

### Step 4: Connecting Your Bot
In your Telegram bot code, make a POST request to your new URL:
- **URL**: `https://your-app-name.onrender.com/moderate`
- **Header**: `X-API-Key: <paste-your-key-here>`
- **Body**: form-data containing the `file`
