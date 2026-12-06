from src.Confrig import *
import psycopg
import json

class Database:
    def __init__(self):
        self.connection = None

    def connect(self):
        self.connection = psycopg.connect(
            host=DB_HOST,
            user=DB_USER,
            password=DB_PASSWORD,
            dbname=DB_NAME,
            port=DB_PORT
        )
        print("Connection established with the Database.")

    def create_tables(self):
        with self.connection.cursor() as cursor:
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                conversation_id INTEGER NOT NULL,
                role varchar(20) NOT NULL,
                content TEXT NOT NULL
            );
            """)
            self.connection.commit()
        print("Tables created successfully.")

    def save_messages(self, conversation_id, role, content):
        with self.connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO messages (conversation_id, role, content)
                VALUES (%s, %s, %s)
            """, (conversation_id, role, content))
            self.connection.commit()

    def get_messages(self, conversation_id):
        with self.connection.cursor() as cursor:
            cursor.execute("""
                SELECT role, content
                FROM messages
                WHERE conversation_id = %s
                ORDER BY id
            """, (conversation_id,))
            rows = cursor.fetchall()
            messages = []
            for row in rows:
                messages.append({
                    "role": row[0],
                    "content": row[1],
                })
            return messages

    def create_memories(self):
        with self.connection.cursor() as cursor:
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories(
                id SERIAL PRIMARY KEY,
                conversation_id INTEGER NOT NULL,
                memory TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)
            self.connection.commit()
        print("Memories successfully created")

    def save_memory(self, conversation_id, memory):
        with self.connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO memories(conversation_id, memory)
                VALUES (%s, %s)
            """, (conversation_id, memory))
            self.connection.commit()

    def get_memory(self, conversation_id):
        with self.connection.cursor() as cursor:
            cursor.execute("""
                SELECT memory, conversation_id
                FROM memories
                WHERE conversation_id = %s
                ORDER BY id
            """, (conversation_id,))
            rows = cursor.fetchall()
            memories = []
            for row in rows:
                memories.append({
                    "memory": row[0],
                })
            return memories

    def memory_exists(self, conversation_id, memory):
        with self.connection.cursor() as cursor:
            cursor.execute("""
                SELECT 1
                FROM memories
                WHERE conversation_id = %s
                AND memory = %s
                LIMIT 1
            """, (conversation_id, memory))
            exists = cursor.fetchone() is not None
        return exists

    # ---------------- TEMPORAL CONTRADICTION-AWARE MEMORY ----------------

    def create_temporal_memories_table(self):
        with self.connection.cursor() as cursor:
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS temporal_memories (
                id SERIAL PRIMARY KEY,
                conversation_id INTEGER NOT NULL,
                entity VARCHAR(255) NOT NULL,
                attribute VARCHAR(255) NOT NULL,
                value TEXT NOT NULL,
                category VARCHAR(100),
                status VARCHAR(50) NOT NULL DEFAULT 'current',
                version INTEGER NOT NULL DEFAULT 1,
                temporal_anchor VARCHAR(100),
                valid_from TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                valid_to TIMESTAMP,
                recorded_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                conflict_note TEXT,
                embedding JSONB
            );
            ALTER TABLE temporal_memories ADD COLUMN IF NOT EXISTS temporal_anchor VARCHAR(100);
            CREATE INDEX IF NOT EXISTS idx_temporal_entity ON temporal_memories (conversation_id, entity, attribute);
            CREATE INDEX IF NOT EXISTS idx_temporal_status ON temporal_memories (status);
            """)
            self.connection.commit()
        print("Temporal memories table ready.")

    def save_temporal_memory(
        self,
        conversation_id: int,
        entity: str,
        attribute: str,
        value: str,
        category: str = None,
        status: str = "current",
        version: int = 1,
        temporal_anchor: str = None,
        valid_from=None,
        valid_to=None,
        conflict_note: str = None,
        embedding: list = None
    ) -> int:
        with self.connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO temporal_memories (
                    conversation_id, entity, attribute, value, category,
                    status, version, temporal_anchor, valid_from, valid_to, conflict_note, embedding
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    COALESCE(%s, CURRENT_TIMESTAMP), %s, %s, %s
                ) RETURNING id;
            """, (
                conversation_id, entity, attribute, value, category,
                status, version, temporal_anchor, valid_from, valid_to, conflict_note,
                json.dumps(embedding) if embedding else None
            ))
            new_id = cursor.fetchone()[0]
            self.connection.commit()
            return new_id

    def update_temporal_memory(
        self,
        record_id: int,
        status: str = None,
        valid_to=None,
        conflict_note: str = None
    ):
        with self.connection.cursor() as cursor:
            updates = []
            params = []
            if status is not None:
                updates.append("status = %s")
                params.append(status)
            if valid_to is not None:
                updates.append("valid_to = %s")
                params.append(valid_to)
            if conflict_note is not None:
                updates.append("conflict_note = %s")
                params.append(conflict_note)

            if updates:
                params.append(record_id)
                query = f"UPDATE temporal_memories SET {', '.join(updates)} WHERE id = %s;"
                cursor.execute(query, tuple(params))
                self.connection.commit()

    def get_temporal_memories_by_entity(self, conversation_id: int, entity: str, attribute: str = None):
        with self.connection.cursor() as cursor:
            if attribute:
                cursor.execute("""
                    SELECT id, conversation_id, entity, attribute, value, category,
                           status, version, temporal_anchor, valid_from, valid_to, recorded_at, conflict_note, embedding
                    FROM temporal_memories
                    WHERE conversation_id = %s AND LOWER(entity) = LOWER(%s) AND LOWER(attribute) = LOWER(%s)
                    ORDER BY version DESC, id DESC;
                """, (conversation_id, entity, attribute))
            else:
                cursor.execute("""
                    SELECT id, conversation_id, entity, attribute, value, category,
                           status, version, temporal_anchor, valid_from, valid_to, recorded_at, conflict_note, embedding
                    FROM temporal_memories
                    WHERE conversation_id = %s AND LOWER(entity) = LOWER(%s)
                    ORDER BY version DESC, id DESC;
                """, (conversation_id, entity))
            rows = cursor.fetchall()
            return self._format_temporal_rows(rows)

    def get_all_temporal_memories(self, conversation_id: int = None, status: str = None):
        with self.connection.cursor() as cursor:
            query = """
                SELECT id, conversation_id, entity, attribute, value, category,
                       status, version, temporal_anchor, valid_from, valid_to, recorded_at, conflict_note, embedding
                FROM temporal_memories
            """
            conditions = []
            params = []
            if conversation_id is not None:
                conditions.append("conversation_id = %s")
                params.append(conversation_id)
            if status is not None:
                conditions.append("status = %s")
                params.append(status)

            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            query += " ORDER BY id DESC;"

            cursor.execute(query, tuple(params))
            rows = cursor.fetchall()
            return self._format_temporal_rows(rows)

    # ---------------- ADAPTIVE AGENT ACTIVATION (MVOI FEEDBACK) ----------------

    def create_agent_feedback_table(self):
        with self.connection.cursor() as cursor:
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_feedback (
                id              SERIAL PRIMARY KEY,
                conversation_id INTEGER,
                turn_index      INTEGER,
                agent_name      VARCHAR(50),
                activated       BOOLEAN,
                mvoi_score      FLOAT,
                predicted_delta FLOAT,
                actual_delta    FLOAT,
                tokens_used     INTEGER,
                latency_ms      INTEGER,
                recorded_at     TIMESTAMP DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_feedback_agent ON agent_feedback (agent_name, conversation_id);
            """)
            self.connection.commit()
        print("Agent feedback table ready.")

    def log_agent_feedback(
        self,
        conversation_id: int,
        turn_index: int,
        agent_name: str,
        activated: bool,
        mvoi_score: float,
        predicted_delta: float,
        actual_delta: float,
        tokens_used: int,
        latency_ms: int,
    ):
        with self.connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO agent_feedback
                    (conversation_id, turn_index, agent_name, activated,
                     mvoi_score, predicted_delta, actual_delta, tokens_used, latency_ms)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
            """, (
                conversation_id, turn_index, agent_name, activated,
                mvoi_score, predicted_delta, actual_delta, tokens_used, latency_ms
            ))
            self.connection.commit()

    def get_agent_feedback(self, agent_name: str, conversation_id: int = None, limit: int = 50):
        with self.connection.cursor() as cursor:
            if conversation_id is not None:
                cursor.execute("""
                    SELECT agent_name, activated, mvoi_score, predicted_delta,
                           actual_delta, tokens_used, latency_ms, recorded_at
                    FROM agent_feedback
                    WHERE agent_name = %s AND conversation_id = %s
                    ORDER BY id ASC
                    LIMIT %s;
                """, (agent_name, conversation_id, limit))
            else:
                cursor.execute("""
                    SELECT agent_name, activated, mvoi_score, predicted_delta,
                           actual_delta, tokens_used, latency_ms, recorded_at
                    FROM agent_feedback
                    WHERE agent_name = %s
                    ORDER BY id ASC
                    LIMIT %s;
                """, (agent_name, limit))
            rows = cursor.fetchall()
            return [
                {
                    "agent_name":      r[0],
                    "activated":       r[1],
                    "mvoi_score":      r[2],
                    "predicted_delta": r[3],
                    "actual_delta":    r[4],
                    "tokens_used":     r[5],
                    "latency_ms":      r[6],
                    "recorded_at":     str(r[7]) if r[7] else None,
                }
                for r in rows
            ]

    def get_turn_index(self, conversation_id: int) -> int:
        """Returns the current turn count for a conversation (number of user messages)."""
        with self.connection.cursor() as cursor:
            cursor.execute("""
                SELECT COUNT(*) FROM messages
                WHERE conversation_id = %s AND role = 'user';
            """, (conversation_id,))
            row = cursor.fetchone()
            return row[0] if row else 0

    def _format_temporal_rows(self, rows):
        records = []
        for r in rows:
            emb = r[13]
            if isinstance(emb, str):
                try:
                    emb = json.loads(emb)
                except Exception:
                    emb = []
            records.append({
                "id": r[0],
                "conversation_id": r[1],
                "entity": r[2],
                "attribute": r[3],
                "value": r[4],
                "category": r[5],
                "status": r[6],
                "version": r[7],
                "temporal_anchor": r[8],
                "valid_from": str(r[9]) if r[9] else None,
                "valid_to": str(r[10]) if r[10] else None,
                "recorded_at": str(r[11]) if r[11] else None,
                "conflict_note": r[12],
                "embedding": emb or []
            })
        return records
