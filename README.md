# History-Aware-Token-Optimization-and-Adaptive-Multi-Agent-QA-System
Resource-aware AI chatbot featuring ML-driven marginal token allocation, semantic repeat-query caching, PostgreSQL temporal contradiction-aware memory versioning, and online MVOI adaptive multi-agent routing to maximize answer quality per token. Built with Groq LLM, HuggingFace, Streamlit &amp; tiktoken.

Overview
Traditional LLM-based QA systems face challenges such as limited context windows, unnecessary token consumption, outdated memories, and inefficient agent execution.
This project proposes a resource-aware QA framework with three major modules.
<img width="1070" height="1455" alt="System Architecture" src="https://github.com/user-attachments/assets/36450d0f-6600-4c4f-b284-18de97970907" />

<img width="1499" height="2476" alt="Query Workflow" src="https://github.com/user-attachments/assets/06aa58e3-dce9-4a5f-9b42-bafed6caebdc" />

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
<img width="309" height="539" alt="Project Directory Structure" src="https://github.com/user-attachments/assets/17aa6c82-70ef-4865-925c-d4bf44952b6d" />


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
   
<img width="612" height="470" alt="Tech Stacks" src="https://github.com/user-attachments/assets/ea9832aa-8c27-4ee8-8769-06e2ae10aacb" />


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



