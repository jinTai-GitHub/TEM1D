import numpy as np
import pandas as pd
import os, sys
import utlsFunc_io
import utlsFunc_cmd

def splitLine(inDataFile, outDir, ):
    in_data = pd.read_table(inDataFile, low_memory=False)[1:]
    # 去除列名的空格
    in_data.columns = in_data.columns.str.strip()
    #去除Unnamed
    for col in in_data.columns:
        if col.startswith('Unnamed'):
            in_data.drop(col, axis=1, inplace=True)
    #将file和utc列提取出来，其余列转换为数值类型
    text_pdframe = in_data[['file', 'utc']]
    inDataPdFrame = in_data.drop(columns=['file', 'utc'], axis=1)
    inDataPdFrame = inDataPdFrame.apply(pd.to_numeric)
    #将text_pdframe插入到numeric_pdframe的第一列和第二列
    inDataPdFrame.insert(1, 'file', text_pdframe['file'])
    inDataPdFrame.insert(2, 'utc', text_pdframe['utc'])
    print(f"inData.shape:{inDataPdFrame.shape}")
    line_cols = inDataPdFrame['Line'].values
    lineColumnsSet = set(line_cols)
    # 统计每个测线的点数数量
    lineCountsDict= {str(line): int((line_cols == line).sum()) for line in lineColumnsSet}
    # print(f"lineColumnsSet:{lineColumnsSet}")
    print(f"lineCountsDict:{lineCountsDict}")
    #将每个测线的数据分割出来，保存为单独的txt文件
    if not os.path.exists(outDir):
        os.makedirs(outDir)
    for line in lineColumnsSet:
        lineData = inDataPdFrame[inDataPdFrame['Line'] == line]
        lineData.to_csv(f"{outDir}/{line}_split.txt", sep='\t', index=False)
    print(f"分割完成，保存到目录：{outDir}")
    return inDataPdFrame, lineCountsDict

if __name__ == '__main__':
    import utlsFunc_cmd
    params_dict, description_dict, args = utlsFunc_cmd.load_parameters(
        default_param_file='./test_params_dict.json',
        program_description='测线数据分割程序 - 将测深数据按测线分割并保存为单独的txt文件'
    )
    utlsFunc_cmd.print_program_header("测线数据分割程序", args)
    print(f"filename:{__file__}")
    inDataFile = params_dict['split_inDataFile']
    outDir = params_dict['split_outDirPath']
    print(f"inDataFile:{inDataFile}, \noutDir:{outDir}")
    inDataPdFrame, lineCountsDict = splitLine(inDataFile = inDataFile, outDir =outDir)
    print(f"测试完成")
