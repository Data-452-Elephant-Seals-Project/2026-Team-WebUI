# Use an official lightweight Python runtime
FROM python:3.11-slim

# Install system dependencies required for OpenCV (cv2)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory inside the container
WORKDIR /app

# Copy requirements first to leverage Docker's caching mechanism
COPY src/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code into the container
COPY . .

# Expose the port that Flask/Gunicorn will run on
EXPOSE 8080

# Run the web application using Gunicorn
# (Assumes your Flask app instance is named 'app' inside 'src/app.py')
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--chdir", "src", "app:app"]