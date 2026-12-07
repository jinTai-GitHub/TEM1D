import numpy as np

#定义经纬度转换为米勒坐标的方法
def millerToXY(lon, lat):
    xy_coordinate = []
    L = 6381372 * np.pi * 2  #地球周长
    W = L  #平面展开，将周长视为X轴
    H = L / 2  #Y轴约等于周长一半
    mill = 2.3  #米勒投影中的一个常数，范围大约在正负2.3之间
    #循环，因为要批量转换
    for x, y in zip(lon, lat):
        x = x * np.pi / 180  # 将经度从度数转换为弧度
        y = y * np.pi / 180  # 将纬度从度数转换为弧度
        y = 1.25 * np.log(np.tan(0.25 * np.pi + 0.4 * y))  # #这里是米勒投影的转换
        x = (W / 2) + (W / (2 * np.pi)) * x  #这里将弧度转为实际距离 ，转换结果的单位是km
        y = (H / 2) - (H / (2 * mill)) * y  # 这里将弧度转为实际距离 ，转换结果的单位是km
        xy_coordinate.append((int(round(x)), int(round(y))))
    return xy_coordinate

if __name__ == "__main__":
    print(f" filename:{__file__}")
    print("测试经纬度转米勒坐标:")
    lon = [116.418757, 116.419204, 116.419683]
    lat = [39.921984, 39.921586, 39.921122]
    print(millerToXY(lon, lat))