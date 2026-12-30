using MamboTTS.Application;
using MamboTTS.Domain;
using Microsoft.Data.Sqlite;

namespace MamboTTS.Infrastructure.Persistence;

public sealed class SqliteStore : IHistoryStore, ILexiconStore
{
    private readonly string _connStr;
    private readonly object _lock = new();

    public SqliteStore(string? dbPath = null)
    {
        if (string.IsNullOrWhiteSpace(dbPath))
        {
            dbPath = AppPaths.DatabasePath;
        }
        else
        {
            Directory.CreateDirectory(Path.GetDirectoryName(dbPath)!);
        }
        _connStr = new SqliteConnectionStringBuilder { DataSource = dbPath }.ToString();
        Migrate();
    }

    private SqliteConnection Open()
    {
        var conn = new SqliteConnection(_connStr);
        conn.Open();
        return conn;
    }

    private void Migrate()
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = @"
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_text TEXT NOT NULL,
                    speed REAL NOT NULL,
                    accepted_at TEXT NOT NULL,
                    finished_at TEXT NULL,
                    status INTEGER NOT NULL,
                    partially_played INTEGER NOT NULL DEFAULT 0,
                    end_reason TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_history_accepted ON history(accepted_at DESC);
                CREATE TABLE IF NOT EXISTS lexicon (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_term TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    reading_text TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                PRAGMA user_version = 1;
            ";
            cmd.ExecuteNonQuery();
        }
    }

    public long InsertAccepted(string originalText, float speed, DateTimeOffset acceptedAt)
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = @"
                INSERT INTO history (original_text, speed, accepted_at, status, partially_played, end_reason)
                VALUES ($text, $speed, $acc, $st, 0, '');
                SELECT last_insert_rowid();
            ";
            cmd.Parameters.AddWithValue("$text", originalText);
            cmd.Parameters.AddWithValue("$speed", speed);
            cmd.Parameters.AddWithValue("$acc", acceptedAt.ToString("O"));
            cmd.Parameters.AddWithValue("$st", (int)MessageStatus.Pending);
            return (long)(cmd.ExecuteScalar() ?? 0L);
        }
    }

    public void UpdateTerminal(long id, MessageStatus status, bool partiallyPlayed, string endReason)
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = @"
                UPDATE history
                SET status = $st, partially_played = $pp, end_reason = $reason, finished_at = $fin
                WHERE id = $id;
            ";
            cmd.Parameters.AddWithValue("$st", (int)status);
            cmd.Parameters.AddWithValue("$pp", partiallyPlayed ? 1 : 0);
            cmd.Parameters.AddWithValue("$reason", endReason ?? "");
            cmd.Parameters.AddWithValue("$fin", DateTimeOffset.Now.ToString("O"));
            cmd.Parameters.AddWithValue("$id", id);
            cmd.ExecuteNonQuery();
        }
    }

    public void MarkUnfinishedAsInterrupted()
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = @"
                UPDATE history
                SET status = $interrupted, finished_at = $fin, end_reason = '上次会话异常中断'
                WHERE status IN (0, 1, 2, 3);
            ";
            cmd.Parameters.AddWithValue("$interrupted", (int)MessageStatus.Interrupted);
            cmd.Parameters.AddWithValue("$fin", DateTimeOffset.Now.ToString("O"));
            cmd.ExecuteNonQuery();
        }
    }

    public IReadOnlyList<HistoryRecord> Query(string? search = null, MessageStatus? statusFilter = null, int? withinDays = null, int limit = 200)
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            var where = new List<string>();
            if (!string.IsNullOrWhiteSpace(search))
            {
                where.Add("original_text LIKE $q");
                cmd.Parameters.AddWithValue("$q", $"%{search.Trim()}%");
            }
            if (statusFilter.HasValue)
            {
                where.Add("status = $st");
                cmd.Parameters.AddWithValue("$st", (int)statusFilter.Value);
            }
            if (withinDays.HasValue && withinDays.Value > 0)
            {
                where.Add("accepted_at >= $since");
                cmd.Parameters.AddWithValue("$since", DateTimeOffset.Now.AddDays(-withinDays.Value).ToString("O"));
            }
            string whereSql = where.Count > 0 ? "WHERE " + string.Join(" AND ", where) : "";
            cmd.CommandText = $@"
                SELECT id, original_text, speed, accepted_at, finished_at, status, partially_played, end_reason
                FROM history {whereSql}
                ORDER BY id DESC
                LIMIT $lim;
            ";
            cmd.Parameters.AddWithValue("$lim", limit);

            var list = new List<HistoryRecord>();
            using var r = cmd.ExecuteReader();
            while (r.Read())
            {
                list.Add(new HistoryRecord
                {
                    Id = r.GetInt64(0),
                    OriginalText = r.GetString(1),
                    Speed = (float)r.GetDouble(2),
                    AcceptedAt = DateTimeOffset.Parse(r.GetString(3)),
                    FinishedAt = r.IsDBNull(4) ? null : DateTimeOffset.Parse(r.GetString(4)),
                    Status = (MessageStatus)r.GetInt32(5),
                    PartiallyPlayed = r.GetInt32(6) != 0,
                    EndReason = r.GetString(7)
                });
            }
            return list;
        }
    }

    public void Delete(long id)
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = "DELETE FROM history WHERE id = $id;";
            cmd.Parameters.AddWithValue("$id", id);
            cmd.ExecuteNonQuery();
        }
    }

    public void DeleteMany(IEnumerable<long> ids)
    {
        lock (_lock)
        {
            using var conn = Open();
            using var tx = conn.BeginTransaction();
            using var cmd = conn.CreateCommand();
            cmd.Transaction = tx;
            cmd.CommandText = "DELETE FROM history WHERE id = $id;";
            var p = cmd.Parameters.Add("$id", SqliteType.Integer);
            foreach (var id in ids)
            {
                p.Value = id;
                cmd.ExecuteNonQuery();
            }
            tx.Commit();
        }
    }

    public void ClearAll()
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = "DELETE FROM history;";
            cmd.ExecuteNonQuery();
        }
    }

    public IReadOnlyList<LexiconEntry> GetAll()
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = "SELECT id, source_term, reading_text, updated_at FROM lexicon ORDER BY id DESC;";
            var list = new List<LexiconEntry>();
            using var r = cmd.ExecuteReader();
            while (r.Read())
            {
                list.Add(new LexiconEntry
                {
                    Id = r.GetInt64(0),
                    SourceTerm = r.GetString(1),
                    ReadingText = r.GetString(2),
                    UpdatedAt = DateTimeOffset.Parse(r.GetString(3))
                });
            }
            return list;
        }
    }

    public long Upsert(long id, string sourceTerm, string readingText)
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            if (id > 0)
            {
                cmd.CommandText = "UPDATE lexicon SET source_term = $src, reading_text = $rd, updated_at = $up WHERE id = $id;";
                cmd.Parameters.AddWithValue("$id", id);
                cmd.Parameters.AddWithValue("$src", sourceTerm.Trim());
                cmd.Parameters.AddWithValue("$rd", readingText.Trim());
                cmd.Parameters.AddWithValue("$up", DateTimeOffset.Now.ToString("O"));
                cmd.ExecuteNonQuery();
                return id;
            }
            cmd.CommandText = @"
                INSERT INTO lexicon (source_term, reading_text, updated_at)
                VALUES ($src, $rd, $up)
                ON CONFLICT(source_term) DO UPDATE SET reading_text = excluded.reading_text, updated_at = excluded.updated_at;
                SELECT id FROM lexicon WHERE source_term = $src;
            ";
            cmd.Parameters.AddWithValue("$src", sourceTerm.Trim());
            cmd.Parameters.AddWithValue("$rd", readingText.Trim());
            cmd.Parameters.AddWithValue("$up", DateTimeOffset.Now.ToString("O"));
            return (long)(cmd.ExecuteScalar() ?? 0L);
        }
    }

    void ILexiconStore.Delete(long id)
    {
        lock (_lock)
        {
            using var conn = Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = "DELETE FROM lexicon WHERE id = $id;";
            cmd.Parameters.AddWithValue("$id", id);
            cmd.ExecuteNonQuery();
        }
    }
}

