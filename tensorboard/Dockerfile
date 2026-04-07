# TensorBoard 轻量级镜像
FROM python:3.11-slim

WORKDIR /app

# 安装 TensorBoard
RUN pip install --no-cache-dir tensorboard

# 创建日志目录
RUN mkdir -p /logs

# 暴露端口
EXPOSE 6006

# 启动 TensorBoard
CMD ["tensorboard", "--logdir=/logs", "--host=0.0.0.0", "--port=6006"]
