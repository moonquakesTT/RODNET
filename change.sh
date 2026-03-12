#!/bin/bash
# 修复 RODNet DCN 模块，使其兼容 PyTorch 2.x + CUDA 12.x

set -e  # 遇到错误即退出

echo "=== 开始修复 DCN 模块 ==="

DCN_SRC_DIR="rodnet/ops/dcn/src"

if [ ! -d "$DCN_SRC_DIR" ]; then
    echo "错误：找不到 $DCN_SRC_DIR，请确保在项目根目录运行此脚本"
    exit 1
fi

cd "$DCN_SRC_DIR"

# 1. 替换 AT_CHECK -> TORCH_CHECK
echo "正在替换 AT_CHECK -> TORCH_CHECK ..."
find . -name "*.cpp" -o -name "*.cu" | xargs sed -i 's/AT_CHECK/TORCH_CHECK/g'

# 2. 替换 AT_ASSERT -> TORCH_CHECK (可选，但建议)
echo "正在替换 AT_ASSERT -> TORCH_CHECK ..."
find . -name "*.cpp" -o -name "*.cu" | xargs sed -i 's/AT_ASSERT/TORCH_CHECK/g'

# 3. 替换 at::cuda::getCurrentCUDAStream -> c10::cuda::getCurrentCUDAStream
echo "正在替换 CUDA 流 API ..."
find . -name "*.cu" | xargs sed -i 's/at::cuda::getCurrentCUDAStream/c10::cuda::getCurrentCUDAStream/g'

# 4. 在缺少头文件的 .cu 文件中添加 #include <c10/cuda/CUDAStream.h>
echo "正在添加必要的头文件 ..."
for f in *.cu; do
    if ! grep -q "#include <c10/cuda/CUDAStream.h>" "$f"; then
        # 在文件开头插入头文件（如果文件以 #include 开头，则插在第一个 #include 之后？这里简单插在第一行）
        sed -i '1i #include <c10/cuda/CUDAStream.h>' "$f"
        echo "已向 $f 添加头文件"
    fi
done

# 5. 替换 Tensor.data<T>() -> Tensor.data_ptr<T>()（消除废弃警告，可选但推荐）
echo "正在替换 .data< 为 .data_ptr< ..."
find . -name "*.cpp" -o -name "*.cu" | xargs sed -i 's/\.data</.data_ptr</g'

echo "=== 修复完成 ==="

# 返回项目根目录
cd ../../../..

# 6. 清理旧构建文件
echo "正在清理旧构建文件..."
rm -rf build dist *.egg-info

# 7. 重新编译（使用 --no-build-isolation）
echo "正在重新编译 DCN 扩展..."
pip install --no-build-isolation -e .

echo "=== 所有步骤执行完毕，请检查输出 ==="