# Use a slim official Python image as the base
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Copy dependency list first (so Docker can cache this layer
# and doesn't reinstall packages every time your code changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your project files into the container
COPY . .

# Default command: run the exploration script
# (we'll change this in Week 2/3 as the pipeline grows)
CMD ["python", "explore_data.py"]