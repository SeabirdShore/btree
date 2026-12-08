"""远程执行小工具：用 paramiko 跑一条命令，密码从环境变量 BTR_SSH_PASSWORD 读取。

用法: python tools/ssh_run.py <host> <port> <user> "<command>"
"""

import os
import sys

import paramiko


def main() -> int:
    host, port, user, command = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    if command.startswith("@"):  # "@path" 表示从文件读取命令（避免 shell 引号转义）
        with open(command[1:], "r", encoding="utf-8") as f:
            command = f.read()
    password = os.environ.get("BTR_SSH_PASSWORD")
    if not password:
        print("缺少环境变量 BTR_SSH_PASSWORD", file=sys.stderr)
        return 2

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        host,
        port=port,
        username=user,
        password=password,
        timeout=20,
        banner_timeout=30,
        look_for_keys=False,
        allow_agent=False,
    )
    try:
        stdin, stdout, stderr = client.exec_command(command, timeout=600)
        stdin.close()
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
    finally:
        client.close()

    if out:
        print(out, end="" if out.endswith("\n") else "\n")
    if err:
        print("--- stderr ---")
        print(err, end="" if err.endswith("\n") else "\n")
    print(f"--- exit={code} ---")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
