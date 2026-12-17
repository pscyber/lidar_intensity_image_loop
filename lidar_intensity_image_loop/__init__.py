"""lidar_intensity_image_loop: 点云回环检测 / 重定位 独立工程.

单帧点云 -> 面片强度图 -> SC(俯仰分箱) 候选 -> DINOv2+VLAD 重排 -> 点到面 ICP 几何验证
         -> 位姿解算 -> 地图显示
"""
__version__ = '1.0'
