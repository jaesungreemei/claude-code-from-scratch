import unittest
import os
import asyncio
from unittest.mock import patch, MagicMock
from core import (
    run_bash, run_read, run_write, run_grep, run_glob, run_revert,
    async_bash, async_read, async_write, async_grep, async_glob,
    load_rules, check_permission, dispatch_tools,
    SNAPSHOTS, _ALWAYS_BLOCK
)

class TestCore(unittest.TestCase):

    def setUp(self):
        # Clear snapshots before each test
        SNAPSHOTS.clear()
        self.test_file = "test_file.txt"
        self.test_content = "Hello, world!"
        if os.path.exists(self.test_file):
            os.remove(self.test_file)

    def tearDown(self):
        # Clean up files created during tests
        if os.path.exists(self.test_file):
            os.remove(self.test_file)
        for path in list(SNAPSHOTS.keys()):
            if os.path.exists(path):
                os.remove(path)
        SNAPSHOTS.clear()

    # --- Tests for run_bash ---

    def test_run_bash_success(self):
        output = run_bash("echo 'hello'")
        self.assertEqual(output, "hello")

    def test_run_bash_blocked(self):
        output = run_bash("sudo apt update")
        self.assertEqual(output, "Error: dangerous command blocked")

    def test_run_bash_timeout(self):
        # Using sleep to trigger a potential timeout if we were to set a very low timeout
        # But the default is 120s, so we can't easily trigger it without mocking
        with patch('subprocess.run') as mocked_run:
            import subprocess
            mocked_run.side_effect = subprocess.TimeoutExpired(cmd="sleep 200", timeout=120)
            output = run_bash("sleep 200")
            self.assertEqual(output, "Error: timeout (120s)")

    # --- Tests for run_read ---

    def test_run_read_success(self):
        with open(self.test_file, "w") as f:
            f.write("line1\nline2\nline3")
        output = run_read(self.test_file)
        # run_read returns numbered lines
        self.assertIn("    1\tline1", output)
        self.assertIn("    2\tline2", output)
        self.assertIn("    3\tline3", output)

    def test_run_read_range(self):
        with open(self.test_file, "w") as f:
            f.write("line1\nline2\nline3")
        output = run_read(self.test_file, start_line=2, end_line=2)
        self.assertIn("    2\tline2", output)
        self.assertNotIn("    1\tline1", output)
        self.assertNotIn("    3\tline3", output)

    def test_run_read_not_found(self):
        output = run_read("non_existent_file.txt")
        self.assertTrue(output.startswith("Error: file not found"))

    # --- Tests for run_write ---

    def test_run_write_create(self):
        output = run_write(self.test_file, self.test_content)
        self.assertIn("created", output)
        with open(self.test_file, "r") as f:
            self.assertEqual(f.read(), self.test_content)
        self.assertIsNone(SNAPSHOTS.get(self.test_file))

    def test_run_write_update(self):
        # Create first
        run_write(self.test_file, "old content")
        # Update
        output = run_write(self.test_file, "new content")
        self.assertIn("updated", output)
        with open(self.test_file, "r") as f:
            self.assertEqual(f.read(), "new content")
        self.assertEqual(SNAPSHOTS[self.test_file], "old content")

    # --- Tests for run_grep ---

    def test_run_grep_success(self):
        with open(self.test_file, "w") as f:
            f.write("apple\nbanana\ncherry")
        output = run_grep("banana")
        self.assertIn("banana", output)

    def test_run_grep_no_match(self):
        with open(self.test_file, "w") as f:
            f.write("apple\nbanana\ncherry")
        output = run_grep("durian")
        self.assertEqual(output, "(no matches)")

    # --- Tests for run_glob ---

    def test_run_glob_success(self):
        with open("a.txt", "w") as f: f.write("a")
        with open("b.txt", "w") as f: f.write("b")
        output = run_glob("*.txt")
        self.assertIn("a.txt", output)
        self.assertIn("b.txt", output)
        os.remove("a.txt")
        os.remove("b.txt")

    def test_run_glob_no_match(self):
        output = run_glob("*.nonexistent")
        self.assertEqual(output, "(no matches)")

    # --- Tests for run_revert ---

    def test_run_revert_update(self):
        run_write(self.test_file, "initial")
        run_write(self.test_file, "changed")
        output = run_revert(self.test_file)
        self.assertIn("reverted: " + self.test_file, output)
        with open(self.test_file, "r") as f:
            self.assertEqual(f.read(), "initial")

    def test_run_revert_create(self):
        run_write(self.test_file, "new file")
        output = run_revert(self.test_file)
        self.assertIn("deleted " + self.test_file, output)
        self.assertFalse(os.path.exists(self.test_file))

    def test_run_revert_no_snapshot(self):
        output = run_revert("no_snapshot.txt")
        self.assertTrue(output.startswith("Error: no snapshot"))

    # --- Tests for async tools ---

    def test_async_bash_success(self):
        loop = asyncio.new_event_loop()
        try:
            output = loop.run_until_complete(async_bash("echo 'async hello'"))
            self.assertEqual(output, "async hello")
        finally:
            loop.close()

    def test_async_bash_blocked(self):
        loop = asyncio.new_event_loop()
        try:
            output = loop.run_until_complete(async_bash("sudo rm -rf /"))
            self.assertEqual(output, "Error: dangerous command blocked")
        finally:
            loop.close()

    # --- Tests for load_rules and check_permission ---

    @patch("core.load_rules")
    def test_check_permission_deny(self, mock_load_rules):
        mock_load_rules.return_value = {"always_deny": [{"pattern": "forbidden", "reason": "bad"}]}
        allowed, reason = check_permission("bash", "this is forbidden")
        self.")assertFalse(allowed)
        self.assertEqual(reason, "Denied: bad")

    @patch("core.load_rules")
    def test_check_permission_allow(self, mock_load_rules):
        mock_load_rules.return_value = {"always_allow": [{"pattern": "safe"}]}
        allowed, reason = check_permission("bash", "this is safe")
        self.assertTrue(allowed)
        self.assertEqual(reason, "allowed by policy")

    @patch("core.load_rules")
    @patch("builtins.input", return_value="y")
    def test_check_permission_ask_user_yes(self, mock_input, mock_load_rules):
        mock_load_rules.return_value = {"ask_user": [{"pattern": "dangerous", "reason": "dangerous"}]}
        allowed, reason = check_permission("bash", "this is dangerous")
        self.assertTrue(allowed)
        self.assertEqual(reason, "user decision")

    @patch("core.load_rules")
    @patch("builtins.input", return_value="n")
    def test_check_permission_ask_user_no(self, mock_input, mock_load_rules):
        mock_load_rules.return_value = {"ask_user": [{"pattern": "dangerous", "reason": "dangerous"}]}
        allowed, reason = check_permission("bash", "this is dangerous")
        self.assertFalse(allowed)
        self.assertEqual(reason, "user decision")

    # --- Tests for dispatch_tools ---

    def test_dispatch_tools_success(self):
        # Mocking a tool block
        class MockBlock:
            def __init__(self, id, name, input_dict):
                self.id = id
                self.name = name
                self.input = input_dict
                self.type = "tool_use"

        blocks = [MockBlock("1", "bash", {"command": "echo 'test'"})]
        dispatch = {"bash": lambda inp: run_bash(inp["command"])}
        
        results = dispatch_tools(blocks, dispatch)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["tool_use_id"], "1")
        self.assertEqual(results[0]["content"], "test")

    def test_dispatch_tools_unknown_tool(self):
        class MockBlock:
            def __init__(self, id, name, input_dict):
                self.id = id
                self.name = name
                self.input = input_dict
                self.type = "tool_use"

        blocks = [MockBlock("1", "unknown_tool", {})]
        dispatch = {"bash": lambda inp: run_bash(inp["command"])}
        
        results = dispatch_tools(blocks, dispatch)
        self.assertEqual(len(results), 1)
        self.assertIn("Error: Unknown tool 'unknown_tool'", results[0]["content"])

if __name__ == "__main__":
    unittest.main()
