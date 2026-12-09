import http.client,tempfile,threading,unittest
from pathlib import Path
from arena_bot.server import make_server

class FixtureRouteTests(unittest.TestCase):
    def test_maze_route_serves_its_own_page_and_rejects_control_posts(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'maze.html';path.write_text('<html>Original local Maze fixture</html>')
            server=make_server(port=0,maze_html_path=path,quiet=True)
            worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
            try:
                for method,expected in [('GET',200),('HEAD',200),('POST',405)]:
                    conn=http.client.HTTPConnection(*server.server_address,timeout=2)
                    conn.request(method,'/maze?input_delay_ms=230')
                    res=conn.getresponse();data=res.read();self.assertEqual(res.status,expected)
                    if method=='GET': self.assertIn(b'Original local Maze fixture',data)
                    if method=='HEAD': self.assertEqual(data,b'')
                    if method=='POST': self.assertEqual(res.getheader('Allow'),'GET, HEAD')
                    conn.close()
            finally:
                server.shutdown();server.server_close();worker.join(timeout=2)
