# 🎭 Bollywood Face Matcher

A premium, AI-powered web application that finds your closest Bollywood celebrity lookalikes. Built with FastAPI and PyTorch, this tool offers a stunning interface and high-accuracy face matching.

## ✨ Features

- **🏆 Top-5 Multi-Match:** Returns the 5 most similar celebrities, not just one.
- **📊 Similarity Scores:** View exact similarity percentages for each match.
- **💎 Premium UI:** A dark-themed, glassmorphism-inspired web interface.
- **🚀 High Performance:** Powered by ResNet-50 feature extraction and OpenCV detection.
- **☁️ Cloud Integrated:** Fetches celebrity images dynamically from HuggingFace.

## 🛠️ Tech Stack

- **Backend:** FastAPI, Python
- **AI/ML:** PyTorch, Torchvision (ResNet-50), OpenCV, Scikit-learn
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (Premium Glassmorphism Design)
- **Data:** HuggingFace Datasets

## 🚀 Getting Started

### Prerequisites

- Python 3.12+
- `uv` (recommended for dependency management)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/VashuTheGreat/BollywoodFaceMatcher.git
   cd BollywoodFaceMatcher
   ```

2. Install dependencies:
   ```bash
   uv sync
   ```

### Running the App

Start the FastAPI server:
```bash
uv run .\main.py
```
Open your browser and navigate to `http://localhost:8000`.

## 📂 Project Structure

- `src/`: Core Python components and matching logic.
- `api/`: FastAPI routes and HTML templates.
- `artifacts/`: Model features and temporary uploads.
- `notebooks/`: Research and data ingestion logs.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

---
*Created with ❤️ by Vashu*
