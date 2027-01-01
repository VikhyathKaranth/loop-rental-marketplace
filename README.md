# Loop – AI-Powered Rental Marketplace

Loop is an AI-powered rental marketplace that allows users to list, discover and rent products across different categories. It integrates Artificial Intelligence to provide intelligent recommendations, image analysis and conversational rental assistance.

## Key Features

- **User Authentication:** User registration and login functionality.
- **Product Listings:** Create, update and manage rental listings with images, descriptions and pricing.
- **Search & Discovery:** Search and explore available rental products.
- **Booking Management:** Manage rental bookings and item availability.
- **AI Image Analysis:** Analyse uploaded product images and automatically generate relevant item details.
- **AI Rental Assistant:** Conversational AI assistant that helps users discover products and perform marketplace operations using tool calling.
- **Personalized Recommendations:** Machine Learning-based recommendations based on user preferences and activity.
- **Image Classification:** Deep Learning-based image recognition and classification.
- **RAG Integration:** Retrieval-Augmented Generation for generating context-aware responses using relevant information.

## Technology Stack

**Frontend**
- HTML
- CSS
- JavaScript

**Backend**
- Python
- Flask
- REST APIs

**Database**
- PostgreSQL (Neon)

**AI & Machine Learning**
- Google Gemini API
- Generative AI and LLMs
- AI Agents and Function Calling
- Machine Learning
- Deep Learning
- Retrieval-Augmented Generation (RAG)

**Deployment & Version Control**
- Git
- GitHub
- Render

## Project Architecture

1. Users interact with the marketplace through the web interface.
2. Flask handles backend requests and business logic.
3. PostgreSQL stores user-related marketplace data, listings and bookings.
4. Gemini API provides AI-powered image analysis and conversational assistance.
5. Machine Learning and Deep Learning components support recommendations and image classification.
6. RAG retrieves relevant information to provide context-aware AI responses.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/loop-rental-marketplace.git
cd loop-rental-marketplace
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Set the following environment variables:

```bash
export DATABASE_URL="YOUR_NEON_DATABASE_URL"
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

### 5. Run the application

```bash
python3 app1.py
```

Open the application at:

`http://127.0.0.1:5001`

## Future Enhancements

- Secure server-side authentication and authorization.
- Integration with a payment gateway.
- Improved AI-powered search and recommendations.
- Enhanced rental tracking and delivery management.
