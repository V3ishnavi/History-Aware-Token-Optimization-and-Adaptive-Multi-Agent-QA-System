# History-Aware-Token-Optimization-and-Adaptive-Multi-Agent-QA-System
Resource-aware AI chatbot featuring ML-driven marginal token allocation, semantic repeat-query caching, PostgreSQL temporal contradiction-aware memory versioning, and online MVOI adaptive multi-agent routing to maximize answer quality per token. Built with Groq LLM, HuggingFace, Streamlit &amp; tiktoken.

Overview
Traditional LLM-based QA systems face challenges such as limited context windows, unnecessary token consumption, outdated memories, and inefficient agent execution.
This project proposes a resource-aware QA framework with three major modules.

Proposed Modules :-
1) History-Conditioned Marginal Token Allocation - 
   Extracts important facts from current and previous conversations.
   Uses fact matching, contradiction detection, and version management.
   Stores structured memory in PostgreSQL and vector embeddings using pgvector.
   Maintains three memory states: Current, Superseded, and Disputed.
   Preserves historical information instead of blindly overwriting older facts.
2) Temporal Contradiction-Aware Memory -
   Uses a 12-dimensional feature vector to analyze query complexity, evidence requirements, and historical dependency.
   Calculates the Marginal Value of Information (MVOI) for each agent.
   Selectively activates Memory, Retrieval, Reasoning, and Verifier agents.
   Uses execution feedback to measure actual quality gain and update agent-routing weights.
3) Adaptive Agent Activation -
   Uses a 12-dimensional feature vector to analyze query complexity, evidence requirements, and historical dependency.
   Calculates the Marginal Value of Information (MVOI) for each agent.
   Selectively activates Memory, Retrieval, Reasoning, and Verifier agents.
   Uses execution feedback to measure actual quality gain and update agent-routing weights.

Project Strucutre
project/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── LLM.py
│   ├── Database.py
│   ├── token_allocation/
│   ├── temporal_memory/
│   ├── agent_activation/
│   └── orchestration/
├── data/
├── models/
├── tests/
└── assets/
    └── screenshots/

project/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── LLM.py
│   ├── Database.py
│   ├── token_allocation/
│   ├── temporal_memory/
│   ├── agent_activation/
│   └── orchestration/
├── data/
├── models/
├── tests/
└── assets/
    └── screenshots/

Installation and Execution
1) Clone the repository
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
2. Create and activate a virtual environment
   python -m venv venv
.\venv\Scripts\Activate.ps1
3. Install dependencies
   pip install -r requirements.txt
4. Configure environment variables
   Create a .env file and add your LLM API key and PostgreSQL credentials.
5. Run the application
   streamlit run app.py

Evaluation Metrics
   Query classification accuracy and F1-score
   Token consumption per query
   Retrieval Recall@K
   Answer accuracy and faithfulness
   Response latency
   Agent calls per query
   Execution cost

Key Contributions
   History-aware and dynamic token budget optimization.
   Temporal memory with contradiction detection and version management.
   Adaptive multi-agent execution using marginal information value.
   Feedback-based agent cost and routing optimization.
   Integration with pretrained LLMs without modifying their internal weights.

Future Scope
   Reinforcement learning for token allocation.
   Improved temporal reasoning and contradiction detection.
   Advanced adaptive agent routing.
   Support for multiple LLM providers.
   Extensive benchmarking and performance optimization.




