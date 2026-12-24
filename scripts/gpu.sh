# WSL 에서 그래픽카드로 화면을 그리게 한다 (run_sim.sh, run_sky.sh 가 source 로 읽는다).
# 지정하지 않으면 CPU(llvmpipe)로 그려 시뮬이 몇 배 느려지는 경우가 있다. 끄려면 GPU=0
if [ "${GPU:-1}" = "1" ] && [ -e /dev/dxg ]; then
  export GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}"
  if command -v nvidia-smi >/dev/null; then
    export MESA_D3D12_DEFAULT_ADAPTER_NAME="${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}"
  fi
  # d3d12 로 그리면 Gazebo 메모리가 1분에 180MB 씩 샌다 (gazebosim/gz-sim#2873, mesa/mesa#3983).
  # 간접 그리기(multi draw indirect)를 끄면 새지 않고, 화면은 똑같다
  export MESA_GL_VERSION_OVERRIDE="${MESA_GL_VERSION_OVERRIDE:-4.2}"
  export MESA_EXTENSION_OVERRIDE="${MESA_EXTENSION_OVERRIDE:--GL_ARB_multi_draw_indirect}"
fi
