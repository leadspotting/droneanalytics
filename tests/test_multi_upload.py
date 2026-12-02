from fastapi.testclient import TestClient
from backend.main import app
from backend.state import _missions


def test_batch_append_collision_and_delete():
    saved = _missions.copy()
    body = b'Mission_ID,Latitude,Longitude,Altitude_m\nMULTI,32,34,50\n'
    try:
        with TestClient(app) as client:
            response = client.post('/upload', files=[('files', ('same.csv', body)), ('files', ('same.csv', body))])
            assert response.status_code == 200
            ids = response.json()['missions']
            assert len(set(ids)) == 2
            assert client.post('/upload', files={'files': ('third.csv', body)}).status_code == 200
            before = _missions.copy()
            assert client.post('/upload', files=[('files', ('valid.csv', body)), ('files', ('bad.csv', b'bad'))]).status_code == 400
            assert _missions == before
            rows = client.get('/missions').json()
            first = next(r for r in rows if r['mission_id'] == ids[0])
            assert client.delete('/upload/' + first['file_id']).status_code == 200
            assert ids[0] not in _missions and ids[1] in _missions
            assert all(mid in _missions for mid in saved)
    finally:
        _missions.clear()
        _missions.update(saved)
