"""Local reference HTTP operator tool service built on the deterministic simulator.

Real deployment on an Ascend host should implement the same three endpoints
with real Ascend C compile / correctness / benchmark.
Endpoints: GET /health, POST /compile, /check_correctness, /benchmark.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'environment'))
from tool_backend import SimulatedBackend

DATA = PROJECT / 'data' / 'operator-v3'
BACKEND = SimulatedBackend()
CASES = {}


def load_cases():
    for split in ('train', 'dev', 'test'):
        path = DATA / f'{split}.jsonl'
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                CASES[row['task_id']] = row


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, value):
        body = json.dumps(value, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health':
            return self.reply(200, {'ok': True, 'backend': 'simulated-reference', 'cases': len(CASES)})
        self.reply(404, {'error': 'not found'})

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
            data = json.loads(self.rfile.read(length))
            case = CASES[data['task_id']]
            spec, oracle, code = case['spec'], case['oracle'], data['code']
            if self.path == '/compile':
                return self.reply(200, BACKEND.compile(spec, code))
            if self.path == '/check_correctness':
                return self.reply(200, BACKEND.check_correctness(spec, oracle, code))
            if self.path == '/benchmark':
                return self.reply(200, BACKEND.benchmark(spec, oracle, code))
            self.reply(404, {'error': 'not found'})
        except Exception as error:
            self.reply(400, {'error': type(error).__name__ + ': ' + str(error)[:300]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=18600)
    a = p.parse_args()
    load_cases()
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f'operator tool service (simulated reference) listening on http://{a.host}:{a.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
